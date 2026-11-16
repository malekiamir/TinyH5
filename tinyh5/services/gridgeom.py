"""Pure grid geometry and state for the data grid (Qt-free; contract 4.2.1).

Everything here is plain Python over Python ints (rule 0.12): logical rows, columns and content
pixels may reach 2**63 - 1 and are never NumPy integers or floats. Nothing calls HDF5; the two
numbers :meth:`TileGeometry.for_dataset` needs from the file (the variable-length estimate and
whether the chunk cache is bypassed) come from ``job_grid_open``.

* :class:`CellMetrics` is the Qt-free part of the painter's font metrics, :class:`ColumnCells`
  one painted column and :class:`CellSource` what the painter reads (the controller implements
  it; no I/O, rule 0.13).
* :class:`ColumnLayout` holds the visual order, hidden columns and widths of up to 2**63 - 1
  columns as runs of logical columns plus a width dictionary, answering positions in
  O(log runs + log overrides) [GR9].
* :class:`CellRange` and :class:`Selection64` are the 64-bit cell selection [GR10].
* :class:`SliceSpec` picks the row, column and slider dimensions of a dataset; :class:`TileKey`
  and :class:`TileGeometry` cut the grid into byte- and chunk-bounded tiles and, for heavy
  datasets, read boxes (contract 3.4) [RD13][RD17][V2][V3].
* :class:`GridSelection` is what Copy and Copy as Code act on.

Thread: the UI thread uses all of it; ``job_grid_open`` (I/O thread) builds the geometry.
"""

from __future__ import annotations

import itertools
import math
import operator
import sys
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from tinyh5.core.dtypes import DtypeInfo, FieldInfo
from tinyh5.core.nodeinfo import Layout, NodeInfo
from tinyh5.core.selection import BLOCK_TARGET_BYTES
from tinyh5.core.util import MiB

__all__ = [
    "AUTO_COLUMN_MAX_PX",
    "DECODE_DEBOUNCE_BYTES",
    "DELIVERED_BOXES",
    "FIELD_GROUP",
    "MAX_COLUMN_PX",
    "MIN_COLUMN_PX",
    "MIN_TILE_ROWS_2D",
    "OBJECT_ROWS_MAX",
    "PREFETCH_MIN_ROWS",
    "QUIET_MS",
    "SEED_ROWS",
    "SUPER_BOX_MAX_BYTES",
    "TILE_BYTES",
    "TILE_COLS",
    "TILE_MAX_CHUNKS",
    "TILE_ROWS_1D",
    "TILE_ROWS_2D",
    "TILE_ROWS_OBJECT",
    "WIDE_COMPOUND_BYTES",
    "CellMetrics",
    "CellRange",
    "CellSource",
    "ColumnCells",
    "ColumnLayout",
    "GridSelection",
    "LayoutState",
    "Selection64",
    "SliceSpec",
    "TileGeometry",
    "TileKey",
    "TileKind",
]

#: Tile rows of a 1-D dataset of a fixed-size type [RD13].
TILE_ROWS_1D: Final = 4_096
#: Tile rows of a compound (any rank) or of a 1-D dataset holding objects [RD3][RD4].
TILE_ROWS_OBJECT: Final = 1_024
#: Tile rows and columns of a 2-D or N-D dataset (row and column dimensions picked) [RD13].
TILE_ROWS_2D: Final = 256
TILE_COLS: Final = 64
#: Matrix tiles halve their rows down to this before they halve their columns.
MIN_TILE_ROWS_2D: Final = 16
#: Bytes one tile may hold: the Slicer's block target, 2 MiB [V2].
TILE_BYTES: Final = BLOCK_TARGET_BYTES
#: Chunks one tile may span (a tile of 4,096 one-element chunks took 93 ms [V9]).
TILE_MAX_CHUNKS: Final = 256
#: Rows of the seed read that measures variable-length elements at open (3.4).
SEED_ROWS: Final = 64
#: Top-level fields per column group of a wide compound [RD6][UX6].
FIELD_GROUP: Final = 64
#: Compounds up to this itemsize read all fields as one group [RD5].
WIDE_COMPOUND_BYTES: Final = 1_024
#: Rows an object-holding tile never exceeds [RD3].
OBJECT_ROWS_MAX: Final = 16_384
#: Prefetch margin in rows at least (3.3 #4).
PREFETCH_MIN_ROWS: Final = 40
#: A decoded chunk above this (about 30 ms of decode) makes a filtered dataset heavy [RD14].
DECODE_DEBOUNCE_BYTES: Final = 32 * MiB
#: Quiet time before a heavy dataset's visible request [RD14].
QUIET_MS: Final = 40
#: Largest read box of a heavy dataset [RD7][V3].
SUPER_BOX_MAX_BYTES: Final = 16 * MiB
#: Column widths a user can set [GR9].
MIN_COLUMN_PX: Final = 40
MAX_COLUMN_PX: Final = 4_000
#: Widest default (dtype-derived) column width (5.2).
AUTO_COLUMN_MAX_PX: Final = 320
#: Delivered read boxes the controller remembers (3.3 #3).
DELIVERED_BOXES: Final = 64

#: Pixels a column adds to its characters: ``ceil(chars × advance) + 16`` (5.2).
_COLUMN_EXTRA_PX: Final = 16
#: Tolerance of the float font metrics in :class:`CellMetrics` (an exact product such as
#: ``5 × 7.2`` may come out a hair above the integer).
_PX_EPS: Final = 1e-9
#: Read boxes are bounded by 1/8 of the BlockCache account, so a box always fits its per-entry
#: limit of 1/4 of the account (``blockcache.py``) and is decoded once (3.4).
_BOX_SHARE_DIVISOR: Final = 8

type TileKind = Literal["scalar", "plain", "matrix", "record"]


def _pow2_floor(n: int) -> int:
    """The largest power of two ``<= max(1, n)``."""
    return 1 << (max(1, n).bit_length() - 1)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ============================================================================== painter inputs
@dataclass(frozen=True, slots=True)
class CellMetrics:
    """The Qt-free part of ``ui.grid.painter.GridMetrics``: character advance of the
    monospaced data font and the fixed heights, from which every width is computed without a
    ``QFontMetrics`` call per column [RN24]."""

    advance: float  #: ``horizontalAdvance("0")`` of the data font (7.22 px Menlo 11.5 pt)
    row_px: int
    header_px: int
    pad_px: int = 4  #: Space.HALF

    def width_for(self, chars: int) -> int:
        """Column width for ``chars`` character cells: ``ceil(chars × advance) + 16`` px."""
        return math.ceil(max(0, chars) * self.advance - _PX_EPS) + _COLUMN_EXTRA_PX

    def max_chars(self, width_px: int) -> int:
        """Character cells a column of ``width_px`` shows: ``max(1, floor((width_px - 2 ×
        pad_px) / advance))``."""
        if self.advance <= 0:
            return 1
        return max(1, math.floor((width_px - 2 * self.pad_px) / self.advance + _PX_EPS))


@dataclass(slots=True)
class ColumnCells:
    """One visible column's cells for a paint."""

    texts: list[str | None]  #: None: placeholder (tile not loaded)
    styles: bytearray  #: cells style codes (``cells.NORMAL`` ...) | F_TRUNC | F_ESC | F_NUM
    right: bool  #: numbers right-aligned, text left-aligned


class CellSource(Protocol):
    """What the painter reads (implemented by ``GridController``); no method starts I/O
    (rule 0.13). UI thread."""

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        """Texts and styles of rows ``[r0, r1)`` of one column."""
        ...

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:
        """Row-scale labels of rows ``[r0, r1)``, or None without a row scale."""
        ...

    def header(self, logical: int) -> tuple[str | None, str]:
        """(line 1, or None while its column-scale tile loads; line 2)."""
        ...

    def corner_text(self) -> str:
        """The row dimension's label."""
        ...


# ============================================================================== column layout
@dataclass(frozen=True, slots=True)
class LayoutState:
    """A :class:`ColumnLayout`'s user state: visual runs ``(logical start, length)`` and the
    widths the user set ``(logical, px)``."""

    runs: tuple[tuple[int, int], ...]
    widths: tuple[tuple[int, int], ...]


def _clamp_user_px(px: int) -> int:
    return min(max(operator.index(px), MIN_COLUMN_PX), MAX_COLUMN_PX)


class ColumnLayout:
    """Visual order, hidden columns and widths of ``count`` logical columns (up to 2**63 - 1).

    The visual sequence is a list of runs ``[logical start, length]``: a fresh layout is one
    run, a move splits at most three, a hide removes one column from its run. Widths are a
    uniform default, optional per-column defaults (``widths``) and the widths the user set; a
    position is ``v × default + Σ (width - default)`` over the overridden columns before ``v``,
    answered from sorted arrays rebuilt after a reorder (O(k log k) for k overrides) and patched
    in O(k) after a resize. Nothing is ever done per column [GR9]. UI thread.
    """

    __slots__ = (
        "_by_start",
        "_count",
        "_default",
        "_defaults",
        "_dirty",
        "_ov_cum",
        "_ov_vis",
        "_ov_w",
        "_ov_x",
        "_run_vstart",
        "_runs",
        "_user",
        "_visual_count",
    )

    def __init__(
        self, count: int, default_px: int, widths: Mapping[int, int] | None = None
    ) -> None:
        count = operator.index(count)
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        self._count = count
        self._default = 1
        self._defaults: dict[int, int] = {}
        self._user: dict[int, int] = {}
        self._runs: list[list[int]] = [[0, count]] if count else []
        self._run_vstart: list[int] = []
        self._by_start: list[tuple[int, int]] = []
        self._visual_count = 0
        self._dirty = True
        self._ov_vis: list[int] = []  # visual index of each overridden visible column, sorted
        self._ov_w: list[int] = []  # its width
        self._ov_x: list[int] = []  # its content x
        self._ov_cum: list[int] = []  # Σ (width - default) up to and including it
        self._reindex()
        self.set_defaults(default_px, widths)

    # ------------------------------------------------------------------ counts and order
    @property
    def count(self) -> int:
        """Logical columns."""
        return self._count

    @property
    def visual_count(self) -> int:
        """Columns shown (not hidden)."""
        return self._visual_count

    @property
    def hidden_count(self) -> int:
        return self._count - self._visual_count

    @property
    def total_px(self) -> int:
        """Content width of the visible columns."""
        return self.x(self._visual_count)

    def _reindex(self) -> None:
        acc = 0
        vstart = []
        for _, length in self._runs:
            vstart.append(acc)
            acc += length
        self._run_vstart = vstart
        self._visual_count = acc
        self._by_start = sorted((start, i) for i, (start, _) in enumerate(self._runs))
        self._dirty = True

    def logical(self, v: int) -> int:
        """Logical column at visual index ``v``."""
        if not 0 <= v < self._visual_count:
            raise IndexError(f"visual column {v} outside 0..{self._visual_count - 1}")
        i = bisect_right(self._run_vstart, v) - 1
        return self._runs[i][0] + (v - self._run_vstart[i])

    def visual(self, logical: int) -> int | None:
        """Visual index of a logical column; None when it is hidden (or out of range)."""
        k = bisect_right(self._by_start, (logical, len(self._runs))) - 1
        if k < 0:
            return None
        start, i = self._by_start[k]
        if logical < start + self._runs[i][1]:
            return self._run_vstart[i] + logical - start
        return None

    def logical_runs(self, v0: int, v1: int) -> tuple[tuple[int, int], ...]:
        """The visible columns ``[v0, v1)`` as ``(logical start, length)`` runs in visible
        order (M5a contract 4.2.7): consecutive logical columns form one run, so a fresh layout
        gives one run whatever the width. ``v0`` and ``v1`` are clamped to ``[0,
        visual_count]`` as a slice is; an empty range gives ``()``. O(log runs + runs in the
        range), never per column."""
        n = self._visual_count
        v0 = min(max(operator.index(v0), 0), n)
        v1 = min(max(operator.index(v1), 0), n)
        if v1 <= v0:
            return ()
        runs, vstart = self._runs, self._run_vstart
        i = bisect_right(vstart, v0) - 1
        out: list[list[int]] = []
        v = v0
        while v < v1:
            start, length = runs[i]
            off = v - vstart[i]
            take = min(length - off, v1 - v)
            first = start + off
            if out and out[-1][0] + out[-1][1] == first:
                out[-1][1] += take
            else:
                out.append([first, take])
            v += take
            i += 1
        return tuple((a, k) for a, k in out)

    def _split_at(self, v: int) -> int:
        """Make a run boundary at visual index ``v``; returns the index of the run starting
        there."""
        if v >= self._visual_count:
            return len(self._runs)
        i = bisect_right(self._run_vstart, v) - 1
        off = v - self._run_vstart[i]
        if off == 0:
            return i
        start, length = self._runs[i]
        self._runs[i : i + 1] = [[start, off], [start + off, length - off]]
        self._reindex()
        return i + 1

    def _merge(self) -> None:
        out: list[list[int]] = []
        for start, length in self._runs:
            if length <= 0:
                continue
            if out and out[-1][0] + out[-1][1] == start:
                out[-1][1] += length
            else:
                out.append([start, length])
        self._runs = out
        self._reindex()

    def move(self, v_from: int, v_to: int) -> None:
        """Move the column at visual ``v_from`` so that it ends at visual ``v_to``
        (``QHeaderView.moveSection``'s rule)."""
        n = self._visual_count
        if not (0 <= v_from < n and 0 <= v_to < n):
            raise IndexError(f"move({v_from}, {v_to}) outside 0..{n - 1}")
        if v_from == v_to:
            return
        lg = self.logical(v_from)
        i = self._split_at(v_from)
        self._split_at(v_from + 1)
        del self._runs[i]
        self._reindex()
        j = self._split_at(v_to)
        self._runs.insert(j, [lg, 1])
        self._merge()

    def hide(self, logical: int) -> None:
        """Hide a column; does nothing for a hidden column or the last visible one."""
        v = self.visual(logical)
        if v is None or self._visual_count <= 1:
            return
        i = self._split_at(v)
        self._split_at(v + 1)
        del self._runs[i]
        self._merge()

    def show_all(self) -> None:
        """Show every hidden column: the visible order is kept and the hidden columns are
        appended in logical order."""
        if self._visual_count == self._count:
            return
        seen = sorted((s, s + n) for s, n in self._runs)
        missing: list[list[int]] = []
        cur = 0
        for s, e in seen:
            if s > cur:
                missing.append([cur, s - cur])
            cur = max(cur, e)
        if cur < self._count:
            missing.append([cur, self._count - cur])
        self._runs += missing
        self._merge()

    def reordered(self) -> bool:
        """True when the visible order or the hidden set differs from the logical order."""
        if self._count == 0:
            return False
        return not (len(self._runs) == 1 and self._runs[0] == [0, self._count])

    # ------------------------------------------------------------------ widths
    def width(self, logical: int) -> int:
        """Width of a column (also of a hidden one)."""
        px = self._user.get(logical)
        if px is not None:
            return px
        return self._defaults.get(logical, self._default)

    def user_resized(self, logical: int) -> bool:
        """True when the user set this column's width."""
        return logical in self._user

    def _check_logical(self, logical: int) -> int:
        logical = operator.index(logical)
        if not 0 <= logical < self._count:
            raise IndexError(f"column {logical} outside 0..{self._count - 1}")
        return logical

    def set_width(self, logical: int, px: int, *, user: bool = True) -> None:
        """Set a column's width, clamped to ``[MIN_COLUMN_PX, MAX_COLUMN_PX]``; ``user=False``
        sets its default width instead (kept until :meth:`set_defaults`)."""
        logical = self._check_logical(logical)
        px = _clamp_user_px(px)
        if user:
            self._user[logical] = px
        elif px == self._default:
            self._defaults.pop(logical, None)
        else:
            self._defaults[logical] = px
        self._width_changed(logical)

    def set_defaults(self, default_px: int, widths: Mapping[int, int] | None = None) -> None:
        """New default widths (a number-format change, 4.4.4): ``default_px`` for every column
        and ``widths`` per column; the widths the user set are kept."""
        default_px = operator.index(default_px)
        if default_px < 1:
            raise ValueError(f"default_px must be >= 1, got {default_px}")
        defaults: dict[int, int] = {}
        for logical, wanted in (widths or {}).items():
            lg = self._check_logical(logical)
            px = min(max(operator.index(wanted), 1), MAX_COLUMN_PX)
            if px != default_px:
                defaults[lg] = px
        self._default = default_px
        self._defaults = defaults
        self._dirty = True

    def _rebuild(self) -> None:
        d = self._default
        pairs: list[tuple[int, int]] = []
        for logical in self._defaults.keys() | self._user.keys():
            w = self.width(logical)
            if w == d:
                continue
            v = self.visual(logical)
            if v is not None:
                pairs.append((v, w))
        pairs.sort()
        self._ov_vis = [v for v, _ in pairs]
        self._ov_w = [w for _, w in pairs]
        self._recompute_from(0)
        self._dirty = False

    def _recompute_from(self, start: int) -> None:
        d = self._default
        cum = self._ov_cum[start - 1] if start else 0
        del self._ov_x[start:]
        del self._ov_cum[start:]
        for i in range(start, len(self._ov_vis)):
            self._ov_x.append(self._ov_vis[i] * d + cum)
            cum += self._ov_w[i] - d
            self._ov_cum.append(cum)

    def _width_changed(self, logical: int) -> None:
        """Patch the override arrays for one column (no reorder happened)."""
        if self._dirty:
            return
        v = self.visual(logical)
        if v is None:
            return
        w = self.width(logical)
        i = bisect_left(self._ov_vis, v)
        present = i < len(self._ov_vis) and self._ov_vis[i] == v
        if w == self._default:
            if not present:
                return
            del self._ov_vis[i]
            del self._ov_w[i]
        elif present:
            self._ov_w[i] = w
        else:
            self._ov_vis.insert(i, v)
            self._ov_w.insert(i, w)
        self._recompute_from(i)

    def _ensure(self) -> None:
        if self._dirty:
            self._rebuild()

    # ------------------------------------------------------------------ positions
    def x(self, v: int) -> int:
        """Content x of visual column ``v`` (``x(visual_count)`` is the total width)."""
        self._ensure()
        k = bisect_left(self._ov_vis, v)  # overrides strictly before v
        return v * self._default + (self._ov_cum[k - 1] if k else 0)

    def column_at(self, xpx: int) -> int:
        """Visual column containing content pixel ``xpx`` (clamped to the columns; 0 when
        there are none)."""
        n = self._visual_count
        if n == 0 or xpx <= 0:
            return 0
        self._ensure()
        d = self._default
        k = bisect_right(self._ov_x, xpx)  # overridden columns starting at or before xpx
        if k:
            i = k - 1
            start, w = self._ov_x[i], self._ov_w[i]
            if xpx < start + w:
                return self._ov_vis[i]
            base_v, base_x = self._ov_vis[i] + 1, start + w
        else:
            base_v, base_x = 0, 0
        return min(base_v + (xpx - base_x) // d, n - 1)

    def visible(self, offset_px: int, width_px: int) -> list[tuple[int, int, int, int]]:
        """``(visual, logical, x in view, width)`` of the columns with at least one pixel in
        ``[offset_px, offset_px + width_px)``; the first one's x may be negative."""
        n = self._visual_count
        if width_px <= 0 or n == 0:
            return []
        end = offset_px + width_px
        v = self.column_at(offset_px)
        x = self.x(v)
        i = bisect_right(self._run_vstart, v) - 1
        start, length = self._runs[i]
        off = v - self._run_vstart[i]
        out: list[tuple[int, int, int, int]] = []
        while x < end:
            logical = start + off
            w = self.width(logical)
            if x + w > offset_px:
                out.append((v, logical, x - offset_px, w))
            x += w
            v += 1
            if v >= n:
                break
            off += 1
            if off >= length:
                i += 1
                start, length = self._runs[i]
                off = 0
        return out

    # ------------------------------------------------------------------ state
    def snapshot(self) -> LayoutState:
        """The order, hidden set and user widths (default widths are recomputed from the
        dtype when a dataset opens)."""
        return LayoutState(
            runs=tuple((s, n) for s, n in self._runs),
            widths=tuple(sorted(self._user.items())),
        )

    def restore(self, state: LayoutState) -> None:
        """Apply a :meth:`snapshot` of a layout of the same column count. Raises
        :class:`ValueError` (and changes nothing) when the runs do not fit this layout; user
        widths of columns outside it are dropped."""
        runs = [[operator.index(s), operator.index(n)] for s, n in state.runs]
        intervals = sorted((s, s + n) for s, n in runs)
        prev_end = 0
        for s, e in intervals:
            if s < prev_end or e <= s or e > self._count:
                raise ValueError("the saved column layout does not fit this dataset")
            prev_end = e
        if self._count and not runs:
            raise ValueError("the saved column layout shows no column")
        user = {
            operator.index(lg): _clamp_user_px(px)
            for lg, px in state.widths
            if 0 <= lg < self._count
        }
        self._runs = runs
        self._user = user
        self._merge()

    def nbytes(self) -> int:
        """Bytes this layout holds (containers and their int objects; small ints counted as
        if they were not shared, so the figure errs high)."""
        size = sys.getsizeof
        total = 8 * len(ColumnLayout.__slots__)  # the slots themselves
        total += size(self._runs) + sum(size(r) + size(r[0]) + size(r[1]) for r in self._runs)
        total += size(self._by_start) + sum(
            size(t) + size(t[0]) + size(t[1]) for t in self._by_start
        )
        for d in (self._defaults, self._user):
            total += size(d) + sum(size(k) + size(v) for k, v in d.items())
        for arr in (self._run_vstart, self._ov_vis, self._ov_w, self._ov_x, self._ov_cum):
            total += size(arr) + sum(size(v) for v in arr)
        return total


# ============================================================================== selection
@dataclass(frozen=True, slots=True)
class CellRange:
    """Rows ``[r0, r1)`` by visual columns ``[c0, c1)``."""

    r0: int
    r1: int
    c0: int
    c1: int

    def contains(self, r: int, c: int) -> bool:
        return self.r0 <= r < self.r1 and self.c0 <= c < self.c1

    def clip(self, r0: int, r1: int, c0: int, c1: int) -> CellRange | None:
        """The part inside ``[r0, r1) × [c0, c1)``, or None."""
        a, b, c, d = max(self.r0, r0), min(self.r1, r1), max(self.c0, c0), min(self.c1, c1)
        return CellRange(a, b, c, d) if a < b and c < d else None

    @property
    def cells(self) -> int:
        return max(0, self.r1 - self.r0) * max(0, self.c1 - self.c0)


def _rect(a: tuple[int, int], b: tuple[int, int]) -> CellRange:
    return CellRange(min(a[0], b[0]), max(a[0], b[0]) + 1, min(a[1], b[1]), max(a[1], b[1]) + 1)


def _merge_spans(spans: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Sorted, merged ``[start, stop)`` intervals (touching ones joined)."""
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return tuple((s, e) for s, e in out)


class Selection64:
    """64-bit cell selection: a list of rectangles plus the anchor and current cell [GR10].
    Columns are visual columns. UI thread."""

    __slots__ = ("anchor", "cols", "current", "ranges", "rows")

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = max(0, operator.index(rows))
        self.cols = max(0, operator.index(cols))
        self.ranges: list[CellRange] = []
        self.anchor: tuple[int, int] = (0, 0)
        self.current: tuple[int, int] = (0, 0)

    def _cell(self, r: int, c: int) -> tuple[int, int]:
        return (
            min(max(operator.index(r), 0), max(0, self.rows - 1)),
            min(max(operator.index(c), 0), max(0, self.cols - 1)),
        )

    def _single(self, cell: tuple[int, int]) -> list[CellRange]:
        if self.rows == 0 or self.cols == 0:
            return []
        return [CellRange(cell[0], cell[0] + 1, cell[1], cell[1] + 1)]

    def set_extent(self, rows: int, cols: int) -> None:
        """New grid extent: ranges are clipped (empty ones dropped), anchor and current
        clamped."""
        self.rows = max(0, operator.index(rows))
        self.cols = max(0, operator.index(cols))
        kept = (g.clip(0, self.rows, 0, self.cols) for g in self.ranges)
        self.ranges = [g for g in kept if g is not None]
        self.anchor = self._cell(*self.anchor)
        self.current = self._cell(*self.current)

    def click(self, r: int, c: int) -> None:
        """Select one cell; it becomes anchor and current."""
        self.anchor = self.current = self._cell(r, c)
        self.ranges = self._single(self.current)

    def shift_click(self, r: int, c: int) -> None:
        """Extend from the anchor: the last range becomes anchor..(r, c)."""
        self.current = self._cell(r, c)
        if self.rows == 0 or self.cols == 0:
            self.ranges = []
            return
        self.ranges = [*self.ranges[:-1], _rect(self.anchor, self.current)]

    def ctrl_click(self, r: int, c: int) -> None:
        """Add a one-cell range; it becomes anchor and current."""
        self.anchor = self.current = self._cell(r, c)
        self.ranges = [*self.ranges, *self._single(self.current)]

    def drag(self, r: int, c: int) -> None:
        """A drag extends from the press cell, as Shift+click does."""
        self.shift_click(r, c)

    def select_all(self) -> None:
        """Every cell (the anchor and current cell stay)."""
        self.ranges = [CellRange(0, self.rows, 0, self.cols)] if self.rows and self.cols else []

    def select_rows(self, r0: int, r1: int) -> None:
        """Whole rows ``r0..r1`` (inclusive, either order)."""
        a, _ = self._cell(min(r0, r1), 0)
        b, _ = self._cell(max(r0, r1), 0)
        self.ranges = [CellRange(a, b + 1, 0, self.cols)] if self.rows and self.cols else []

    def select_cols(self, c0: int, c1: int) -> None:
        """Whole visual columns ``c0..c1`` (inclusive, either order)."""
        _, a = self._cell(0, min(c0, c1))
        _, b = self._cell(0, max(c0, c1))
        self.ranges = [CellRange(0, self.rows, a, b + 1)] if self.rows and self.cols else []

    def collapse(self) -> None:
        """Select only the current cell (it becomes the anchor)."""
        self.anchor = self.current
        self.ranges = self._single(self.current)

    def is_selected(self, r: int, c: int) -> bool:
        return any(g.contains(r, c) for g in self.ranges)

    def clipped(self, r0: int, r1: int, c0: int, c1: int) -> list[CellRange]:
        """The ranges' parts inside ``[r0, r1) × [c0, c1)`` (what a paint needs)."""
        out = []
        for g in self.ranges:
            part = g.clip(r0, r1, c0, c1)
            if part is not None:
                out.append(part)
        return out

    def count(self) -> int:
        """Cells in the union of the ranges (exact): a sweep over the row bands that keeps the
        ranges crossing the current band, so many small ranges (Ctrl+click after Ctrl+click)
        cost O(k log k), not O(k²)."""
        ranges = [g for g in self.ranges if g.r0 < g.r1 and g.c0 < g.c1]
        if not ranges:
            return 0
        if len(ranges) == 1:
            return ranges[0].cells
        n = len(ranges)
        by_start = sorted(range(n), key=lambda i: ranges[i].r0)
        by_end = sorted(range(n), key=lambda i: ranges[i].r1)
        ys = sorted({v for g in ranges for v in (g.r0, g.r1)})
        active: dict[int, tuple[int, int]] = {}
        si = ei = 0
        total = 0
        for y0, y1 in itertools.pairwise(ys):
            while si < n and ranges[by_start[si]].r0 <= y0:
                g = ranges[by_start[si]]
                active[by_start[si]] = (g.c0, g.c1)
                si += 1
            while ei < n and ranges[by_end[ei]].r1 <= y0:
                active.pop(by_end[ei], None)
                ei += 1
            if active:
                spans = _merge_spans(active.values())
                total += sum(e - s for s, e in spans) * (y1 - y0)
        return total

    def bounding(self) -> CellRange | None:
        """The smallest range holding every range, or None."""
        ranges = [g for g in self.ranges if g.r0 < g.r1 and g.c0 < g.c1]
        if not ranges:
            return None
        return CellRange(
            min(g.r0 for g in ranges),
            max(g.r1 for g in ranges),
            min(g.c0 for g in ranges),
            max(g.c1 for g in ranges),
        )

    def spans(self) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
        """Merged row spans and merged visual column spans of the ranges: Copy copies their
        product, leaving cells no range selects empty (7 #4)."""
        return (
            _merge_spans((g.r0, g.r1) for g in self.ranges),
            _merge_spans((g.c0, g.c1) for g in self.ranges),
        )

    def copy_cells(self) -> int:
        """Cells Copy copies: Σ row spans × Σ column spans."""
        rows, cols = self.spans()
        return sum(e - s for s, e in rows) * sum(e - s for s, e in cols)


# ============================================================================== slices
@dataclass(frozen=True, slots=True)
class SliceSpec:
    """Which dimension the grid shows as rows, which as columns, and the index of every other
    dimension (its slider)."""

    shape: tuple[int, ...]
    row_dim: int  #: -1 for a scalar
    col_dim: int | None  #: None: 1-D, or compound (fields are the columns)
    index: tuple[int, ...]  #: one per dimension; 0 at row_dim and col_dim

    def __post_init__(self) -> None:
        # Python ints only (rule 0.12), whatever the caller passed (NumPy shapes, for one).
        object.__setattr__(self, "shape", tuple(operator.index(s) for s in self.shape))
        object.__setattr__(self, "index", tuple(operator.index(i) for i in self.index))
        object.__setattr__(self, "row_dim", operator.index(self.row_dim))
        if self.col_dim is not None:
            object.__setattr__(self, "col_dim", operator.index(self.col_dim))
        ndim = len(self.shape)
        if len(self.index) != ndim:
            raise ValueError(f"index {self.index} does not match shape {self.shape}")
        if any(s < 0 for s in self.shape):
            raise ValueError(f"negative extent in shape {self.shape}")
        if ndim == 0:
            if self.row_dim != -1 or self.col_dim is not None:
                raise ValueError("a scalar has row_dim -1 and no col_dim")
            return
        if not 0 <= self.row_dim < ndim:
            raise ValueError(f"row_dim {self.row_dim} outside 0..{ndim - 1}")
        if self.col_dim is not None and (
            not 0 <= self.col_dim < ndim or self.col_dim == self.row_dim
        ):
            raise ValueError(f"col_dim {self.col_dim} is not another dimension of {self.shape}")
        for d, (i, s) in enumerate(zip(self.index, self.shape, strict=True)):
            if d in (self.row_dim, self.col_dim):
                if i != 0:
                    raise ValueError(f"index {self.index} is not 0 at the row/column dimension")
            elif not 0 <= i < max(1, s):
                raise ValueError(f"index {i} outside dimension {d} of {self.shape}")

    @staticmethod
    def default(shape: tuple[int, ...], *, compound: bool) -> SliceSpec:
        """The dimensions a dataset opens with (7 #16): rows 0 for 1-D; a compound's longest
        axis (ties: the last) with sliders on the others; else rows ``ndim - 2`` and columns
        ``ndim - 1`` with sliders on the leading axes, except a 3-D shape whose last axis is at
        most 4 long (RGB-like): rows 0, columns 1, slider 2. A shape containing 0 gets the same
        dimensions and no slider."""
        shape = tuple(operator.index(s) for s in shape)
        ndim = len(shape)
        zeros = (0,) * ndim
        if ndim == 0:
            return SliceSpec((), -1, None, ())
        if ndim == 1:
            return SliceSpec(shape, 0, None, zeros)
        if compound:
            longest = max(shape)
            row = max(d for d, s in enumerate(shape) if s == longest)
            return SliceSpec(shape, row, None, zeros)
        if ndim == 3 and shape[2] <= 4:
            return SliceSpec(shape, 0, 1, zeros)
        return SliceSpec(shape, ndim - 2, ndim - 1, zeros)

    def with_index(self, dim: int, value: int) -> SliceSpec:
        """The slider of ``dim`` at ``value`` (clamped to the dimension)."""
        if dim not in self.sliders:
            raise ValueError(f"dimension {dim} has no slider in {self}")
        value = min(max(operator.index(value), 0), self.shape[dim] - 1)
        index = list(self.index)
        index[dim] = value
        return SliceSpec(self.shape, self.row_dim, self.col_dim, tuple(index))

    def with_dims(self, row_dim: int, col_dim: int | None) -> SliceSpec:
        """New row and column dimensions; picking the other picker's dimension swaps the two.
        The new row and column dimensions get index 0, sliders keep their index."""
        ndim = len(self.shape)
        if ndim == 0:
            raise ValueError("a scalar has no dimensions to pick")
        if (col_dim is None) != (self.col_dim is None):
            raise ValueError("the column dimension can only be changed, not added or removed")
        if col_dim is not None and col_dim == row_dim:
            if row_dim != self.row_dim:  # rows took the columns' dimension: columns get rows'
                col_dim = self.row_dim
            else:  # columns took the rows' dimension: rows get the columns'
                row_dim = self.col_dim if self.col_dim is not None else row_dim
        if not 0 <= row_dim < ndim or (col_dim is not None and not 0 <= col_dim < ndim):
            raise ValueError(f"dimensions ({row_dim}, {col_dim}) outside the shape {self.shape}")
        index = tuple(
            0 if d in (row_dim, col_dim) else (i if d not in (self.row_dim, self.col_dim) else 0)
            for d, i in enumerate(self.index)
        )
        return SliceSpec(self.shape, row_dim, col_dim, index)

    def swapped(self) -> SliceSpec:
        """Rows and columns exchanged (unchanged without a column dimension)."""
        if self.col_dim is None:
            return self
        return SliceSpec(self.shape, self.col_dim, self.row_dim, self.index)

    @property
    def sliders(self) -> tuple[int, ...]:
        """Dimensions that get a slider, ascending (none for a shape containing 0)."""
        if 0 in self.shape:
            return ()
        return tuple(d for d in range(len(self.shape)) if d not in (self.row_dim, self.col_dim))

    @property
    def transposed(self) -> bool:
        """The rows come after the columns in the dataset's axis order (``.T`` in code)."""
        return self.col_dim is not None and self.row_dim > self.col_dim

    @property
    def nrows(self) -> int:
        """Grid rows: the row dimension's extent (1 for a scalar)."""
        return self.shape[self.row_dim] if self.row_dim >= 0 else 1


# ============================================================================== tiles
@dataclass(frozen=True, slots=True)
class TileKey:
    """One tile of one source, stable for the life of a view."""

    source: int  #: 0 data; 1 row scale; 2 column scale; 3 + d slider scale of dimension d
    dims: tuple[int, int | None]  #: (row_dim, col_dim)
    index: tuple[int, ...]  #: SliceSpec.index (scale sources: ())
    tr: int  #: tile row
    tc: int  #: column tile, or field group, or 0


def _is_record(dt: DtypeInfo | None) -> bool:
    """A compound shown as columns (complex numbers stored as compounds are one column)."""
    return dt is not None and dt.hdf5_class == "compound" and not dt.is_complex


def _leaf_count(member: FieldInfo) -> int:
    """Grid columns of a top-level member (as ``dtypes._flatten`` expands it)."""
    return len(member.type.flat_fields) if _is_record(member.type) else 1


def _type_bytes(dt: DtypeInfo) -> int:
    """Bytes of one value in memory: the read dtype's itemsize, else the file's."""
    if dt.read_dtype is not None:
        return max(1, int(dt.read_dtype.itemsize))
    return max(1, dt.size)


def _holds_objects(dt: DtypeInfo | None) -> bool:
    if dt is None:
        return False
    if dt.is_object or dt.has_vlen or dt.has_refs:
        return True
    return dt.read_dtype is not None and bool(dt.read_dtype.hasobject)


def _bound_rows(table_rows: int, elem_bytes: int, chunk_rows: int, objects: bool) -> int:
    """Rows of a plain or record tile: the table value under the byte, chunk and object
    bounds (3.4), a power of two."""
    rows = min(table_rows, _pow2_floor(max(1, TILE_BYTES // elem_bytes)))
    if chunk_rows > 0:
        rows = min(rows, _pow2_floor(TILE_MAX_CHUNKS * chunk_rows))
    if objects:
        rows = min(rows, OBJECT_ROWS_MAX)
    return max(1, rows)


def _matrix_tile(elem_bytes: int, chunk_rows: int, chunk_cols: int) -> tuple[int, int]:
    """Rows and columns of a matrix tile: halve the rows down to ``MIN_TILE_ROWS_2D``, then the
    columns down to 1, then the rows down to 1, until the tile holds at most ``TILE_BYTES``
    and spans at most ``TILE_MAX_CHUNKS`` chunks (3.4)."""
    rows, cols = TILE_ROWS_2D, TILE_COLS

    def too_big() -> bool:
        if rows * cols * elem_bytes > TILE_BYTES:
            return True
        if chunk_rows > 0 and chunk_cols > 0:
            return _ceil_div(rows, chunk_rows) * _ceil_div(cols, chunk_cols) > TILE_MAX_CHUNKS
        return False

    while too_big():
        if rows > MIN_TILE_ROWS_2D:
            rows //= 2
        elif cols > 1:
            cols //= 2
        elif rows > 1:
            rows //= 2
        else:
            break
    return rows, cols


def _box_size(tile: int, chunk: int, target: int) -> int:
    """A box length: ``min(chunk, max(tile, target))`` rounded down to a multiple of the tile
    length (at least one tile)."""
    size = min(chunk, max(tile, target)) if chunk > 0 else max(tile, target)
    return max(tile, size - size % tile)


def _box_span(start: int, size: int, period: int, limit: int) -> tuple[int, int]:
    """The box of ``size`` holding ``start``: boxes are counted from the start of each chunk of
    ``period`` (from 0 when ``period`` is 0) and end at the chunk's end."""
    if period > 0:
        base = (start // period) * period
        b0 = base + ((start - base) // size) * size
        return b0, min(b0 + size, base + period, limit)
    b0 = (start // size) * size
    return b0, min(b0 + size, limit)


def _span_tiles(lo: int, hi: int, size: int, extent: int) -> range:
    """Tile numbers of the tiles of ``size`` that intersect ``[lo, hi)`` within ``extent``."""
    lo, hi = max(0, lo), min(hi, extent)
    if hi <= lo:
        return range(0)
    return range(lo // size, (hi - 1) // size + 1)


@dataclass(frozen=True, slots=True)
class TileGeometry:
    """How one view of a dataset is cut into tiles and read boxes (contract 3.4).

    ``tile_rows``/``tile_cols`` are powers of two fixed for the life of the view, so
    :class:`TileKey`\\ s are stable. ``chunk_rows``/``chunk_cols`` (extensions of 4.2.1, only
    set for heavy datasets) are the chunk lengths read boxes are counted from; 0 counts boxes
    from row/column 0.
    """

    kind: TileKind
    nrows: int  #: logical grid rows
    ncols: int  #: logical grid columns
    tile_rows: int
    tile_cols: int  #: TILE_COLS for matrix (bounded), leaves per group (the widest) otherwise
    #: record: top-level names per group; None: one group, all fields
    group_fields: tuple[tuple[str, ...], ...] | None
    group_cols: tuple[tuple[int, int], ...] | None  #: record: leaf columns [c0, c1) per group
    box_rows: int  #: read box (equal to the tile unless heavy)
    box_cols: int
    heavy: bool  #: filtered, decoded chunk > DECODE_DEBOUNCE_BYTES, chunk cache bypassed
    elem_bytes: int  #: bytes per cell (records: per row of the widest group), estimate included
    chunk_rows: int = 0
    chunk_cols: int = 0

    # ------------------------------------------------------------------ construction
    @staticmethod
    def for_dataset(
        info: NodeInfo,
        spec: SliceSpec,
        *,
        block_cache_limit: int,
        elem_bytes: int,
        cache_bypass: bool,
    ) -> TileGeometry:
        """The geometry of ``info`` shown as ``spec`` (no HDF5 call).

        ``elem_bytes`` is what the file says beyond the metadata: the Slicer's estimate of
        variable-length bytes per element (``Slicer.vlen_estimate``, per row of group 0 for a
        compound; 0 for fixed-size types); the read dtype's itemsize (for a record the row
        bytes of its widest group) is added here. ``cache_bypass`` is
        ``FileHandle.rdcc_for(path).bypass``; ``block_cache_limit`` is
        ``budget.limit("block_cache")``. A null dataspace gives an empty plain geometry.
        """
        dt = info.dtype_info
        estimate = max(0, math.ceil(elem_bytes))
        value_bytes = _type_bytes(dt) if dt is not None else max(1, info.itemsize)
        objects = _holds_objects(dt)
        record = _is_record(dt)
        if info.is_empty or info.shape is None:
            return TileGeometry("plain", 0, 0, 1, 1, None, None, 1, 1, False, value_bytes)
        shape = spec.shape
        leaves = len(dt.flat_fields) if dt is not None and record else 1
        if spec.row_dim < 0 or not shape:
            e = value_bytes + estimate
            return TileGeometry("scalar", 1, leaves, 1, leaves, None, None, 1, leaves, False, e)

        chunks = info.chunks
        chunked = info.layout is Layout.CHUNKED and chunks is not None and len(chunks) == len(shape)
        chunk_rows = chunks[spec.row_dim] if chunked and chunks is not None else 0
        chunk_cols = (
            chunks[spec.col_dim]
            if chunked and chunks is not None and spec.col_dim is not None and not record
            else 0
        )
        nrows = shape[spec.row_dim]

        kind: TileKind
        group_fields: tuple[tuple[str, ...], ...] | None = None
        group_cols: tuple[tuple[int, int], ...] | None = None
        if record and dt is not None:
            kind = "record"
            group_fields, group_cols, row_bytes = _record_groups(dt, value_bytes)
            e = row_bytes + estimate
            tile_rows = _bound_rows(TILE_ROWS_OBJECT, e, chunk_rows, objects)
            tile_cols = max((c1 - c0 for c0, c1 in group_cols), default=0)
            ncols = leaves
        elif spec.col_dim is not None:
            kind = "matrix"
            e = value_bytes + estimate
            tile_rows, tile_cols = _matrix_tile(e, chunk_rows, chunk_cols)
            if objects:
                tile_rows = min(tile_rows, OBJECT_ROWS_MAX)
            ncols = shape[spec.col_dim]
        else:
            kind = "plain"
            e = value_bytes + estimate
            table = TILE_ROWS_OBJECT if objects else TILE_ROWS_1D
            tile_rows = _bound_rows(table, e, chunk_rows, objects)
            tile_cols = 1
            ncols = 1

        chunk_bytes = info.chunk_bytes or 0
        heavy = (
            chunked
            and bool(info.filters)
            and chunk_bytes > DECODE_DEBOUNCE_BYTES
            and bool(cache_bypass)
        )
        box_rows, box_cols, period_rows, period_cols = tile_rows, max(1, tile_cols), 0, 0
        if heavy:
            box_bytes = max(1, min(SUPER_BOX_MAX_BYTES, block_cache_limit // _BOX_SHARE_DIVISOR))
            if kind == "matrix":
                box_rows = _box_size(tile_rows, chunk_rows, box_bytes // (TILE_COLS * e))
                wanted = min(max(box_bytes // (box_rows * e), TILE_COLS), chunk_cols)
                box_cols = max(tile_cols, wanted - wanted % tile_cols)
                if chunk_cols % tile_cols == 0:
                    period_cols = chunk_cols
            else:
                box_rows = _box_size(tile_rows, chunk_rows, box_bytes // e)
            if chunk_rows % tile_rows == 0:
                period_rows = chunk_rows
        return TileGeometry(
            kind=kind,
            nrows=nrows,
            ncols=ncols,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            group_fields=group_fields,
            group_cols=group_cols,
            box_rows=box_rows,
            box_cols=box_cols,
            heavy=heavy,
            elem_bytes=e,
            chunk_rows=period_rows,
            chunk_cols=period_cols,
        )

    @staticmethod
    def for_scale(length: int) -> TileGeometry:
        """The geometry of a 1-D dimension scale of ``length`` values (row labels, column
        labels, slider readouts): plain tiles of ``TILE_ROWS_OBJECT`` values (``elem_bytes``
        is not known: 0)."""
        length = max(0, operator.index(length))
        return TileGeometry(
            "plain", length, 1, TILE_ROWS_OBJECT, 1, None, None, TILE_ROWS_OBJECT, 1, False, 0
        )

    # ------------------------------------------------------------------ tiles
    def _column_tiles(self, c0: int, c1: int) -> Iterable[int]:
        """Column tiles (matrix) or field groups (record) intersecting ``[c0, c1)``."""
        if self.kind == "matrix":
            return _span_tiles(c0, c1, self.tile_cols, self.ncols)
        if self.kind == "record":
            groups = self.group_cols or ()
            lo, hi = max(0, c0), min(c1, self.ncols)
            if hi <= lo:
                return range(0)
            first = bisect_right([g[0] for g in groups], lo) - 1 if len(groups) > 1 else 0
            out = []
            for g in range(max(0, first), len(groups)):
                g0, g1 = groups[g]
                if g0 >= hi:
                    break
                if g1 > lo:
                    out.append(g)
            return out
        return range(1) if c1 > c0 and self.ncols > 0 else range(0)

    def _source_span(
        self, rows: tuple[int, int], cols: tuple[int, int], spec: SliceSpec, source: int
    ) -> tuple[int, int]:
        """The range a source's tiles cover: rows for data and the row scale, columns for the
        column scale, the slider's index for a slider scale."""
        if source == 2:
            return cols
        if source >= 3:
            d = source - 3
            i = spec.index[d] if 0 <= d < len(spec.index) else 0
            return (i, i + 1)
        return rows

    def tiles(
        self, rows: tuple[int, int], cols: tuple[int, int], spec: SliceSpec, source: int = 0
    ) -> list[TileKey]:
        """Keys of the tiles intersecting rows ``[r0, r1)`` and logical columns ``[c0, c1)``
        (one contiguous run of logical columns; call once per run of a reordered layout), row
        tile by row tile. O(tiles returned): nothing is enumerated per column.

        For a scale geometry (``source >= 1``) its single axis covers the grid's rows (source
        1), the grid's columns (source 2) or the slider index of dimension ``source - 3``.
        """
        dims = (spec.row_dim, spec.col_dim)
        if source == 0:
            index = spec.index
            if self.kind == "scalar":
                return [TileKey(0, dims, index, 0, 0)]
            row_tiles = _span_tiles(rows[0], rows[1], self.tile_rows, self.nrows)
            col_tiles = list(self._column_tiles(cols[0], cols[1]))
            return [TileKey(0, dims, index, tr, tc) for tr in row_tiles for tc in col_tiles]
        lo, hi = self._source_span(rows, cols, spec, source)
        return [
            TileKey(source, dims, (), tr, 0)
            for tr in _span_tiles(lo, hi, self.tile_rows, self.nrows)
        ]

    def tile_rect(self, key: TileKey) -> tuple[int, int, int, int]:
        """``(r0, r1, c0, c1)`` of a tile, clipped to the grid (logical columns)."""
        if self.kind == "scalar":
            return (0, 1, 0, self.ncols)
        r0 = key.tr * self.tile_rows
        r1 = min(r0 + self.tile_rows, self.nrows)
        if self.kind == "matrix":
            c0 = key.tc * self.tile_cols
            return (r0, r1, c0, min(c0 + self.tile_cols, self.ncols))
        if self.kind == "record":
            groups = self.group_cols or ((0, self.ncols),)
            c0, c1 = groups[key.tc]
            return (r0, r1, c0, c1)
        return (r0, r1, 0, self.ncols)

    def read_box(self, key: TileKey) -> tuple[int, int, int, int]:
        """``(r0, r1, c0, c1)`` the tile is read through: the tile itself unless the dataset is
        heavy, else the bounded box holding it (every tile of a box asks for the same box, so
        one decode serves them all [RD7])."""
        r0, r1, c0, c1 = self.tile_rect(key)
        if not self.heavy:
            return (r0, r1, c0, c1)
        br0, br1 = _box_span(r0, self.box_rows, self.chunk_rows, self.nrows)
        if self.kind == "matrix":
            bc0, bc1 = _box_span(c0, self.box_cols, self.chunk_cols, self.ncols)
            return (br0, br1, bc0, bc1)
        return (br0, br1, c0, c1)

    def box_key(self, key: TileKey) -> tuple[int, int, int, int, int]:
        """``(source, *read_box)``: the key of the controller's delivered-box set."""
        return (key.source, *self.read_box(key))

    def prefetch(  # noqa: PLR0917  (the signature is contract 4.2.1's)
        self,
        rows: tuple[int, int],
        cols: tuple[int, int],
        spec: SliceSpec,
        direction: Literal["down", "up", "right", "left"],
        margin_rows: int,
        margin_cols: int,
    ) -> list[TileKey]:
        """The next tile row (column) in ``direction`` for the visible columns (rows), when the
        viewport's far edge ``rows``/``cols`` is within ``margin_rows``/``margin_cols`` of the
        edge of the last needed tile and there is a next one; else ``[]`` (3.3 #4). Whether a
        key is stored already is the caller's business."""
        if self.kind == "scalar":
            return []
        dims, index = (spec.row_dim, spec.col_dim), spec.index
        r0, r1 = max(0, rows[0]), min(rows[1], self.nrows)
        c0, c1 = max(0, cols[0]), min(cols[1], self.ncols)
        if r1 <= r0 or c1 <= c0:
            return []
        if direction in ("down", "up"):
            if direction == "down":
                tr = (r1 - 1) // self.tile_rows
                edge = min((tr + 1) * self.tile_rows, self.nrows)
                if edge >= self.nrows or edge - r1 > margin_rows:
                    return []
                nxt = tr + 1
            else:
                tr = r0 // self.tile_rows
                if tr == 0 or r0 - tr * self.tile_rows > margin_rows:
                    return []
                nxt = tr - 1
            return [TileKey(0, dims, index, nxt, tc) for tc in self._column_tiles(c0, c1)]
        if self.kind == "plain":
            return []
        groups = self.group_cols or ((0, self.ncols),)
        if self.kind == "matrix":
            first_tc, last_tc = c0 // self.tile_cols, (c1 - 1) // self.tile_cols
            last = _ceil_div(self.ncols, self.tile_cols) - 1
            start = first_tc * self.tile_cols
            end = min((last_tc + 1) * self.tile_cols, self.ncols)
        else:
            col_tiles = list(self._column_tiles(c0, c1))
            first_tc, last_tc = col_tiles[0], col_tiles[-1]
            last = len(groups) - 1
            start, end = groups[first_tc][0], groups[last_tc][1]
        if direction == "right":
            if last_tc >= last or end - c1 > margin_cols:
                return []
            nxt = last_tc + 1
        elif direction == "left":
            if first_tc <= 0 or c0 - start > margin_cols:
                return []
            nxt = first_tc - 1
        else:
            raise ValueError(f"unknown direction {direction!r}")
        return [
            TileKey(0, dims, index, tr, nxt)
            for tr in _span_tiles(r0, r1, self.tile_rows, self.nrows)
        ]


def _record_groups(
    dt: DtypeInfo, value_bytes: int
) -> tuple[tuple[tuple[str, ...], ...] | None, tuple[tuple[int, int], ...], int]:
    """``(group_fields, group_cols, row bytes of the widest group)`` of a compound: one group of
    all fields up to ``WIDE_COMPOUND_BYTES`` (or ``FIELD_GROUP`` top-level fields), else aligned
    groups of ``FIELD_GROUP`` top-level fields [RD5][RD6]."""
    fields = dt.fields
    ncols = len(dt.flat_fields)
    counts = [_leaf_count(m) for m in fields]
    if value_bytes <= WIDE_COMPOUND_BYTES or len(fields) <= FIELD_GROUP or sum(counts) != ncols:
        return None, ((0, ncols),), value_bytes
    names: list[tuple[str, ...]] = []
    cols: list[tuple[int, int]] = []
    widest = 0
    c0 = 0
    for g in range(0, len(fields), FIELD_GROUP):
        members = fields[g : g + FIELD_GROUP]
        width = sum(counts[g : g + FIELD_GROUP])
        names.append(tuple(m.name for m in members))
        cols.append((c0, c0 + width))
        c0 += width
        widest = max(widest, sum(_type_bytes(m.type) for m in members))
    return tuple(names), tuple(cols), max(1, widest)


# ============================================================================== copy target
@dataclass(frozen=True, slots=True)
class GridSelection:
    """What Copy and Copy as Code act on: a box of the dataset in grid orientation."""

    spec: SliceSpec
    rows: tuple[int, int]  #: [r0, r1) of row_dim
    cols: tuple[int, int] | None  #: [c0, c1) of col_dim, logical; None for 1-D and compound
    #: compound: top-level members of the selected leaves, in file order; None = all
    fields: tuple[str, ...] | None
    leaves: tuple[str, ...]  #: compound: selected dotted leaves (all leaves of `fields` → ())
    reordered: bool  #: the visible order or hidden columns differ from file order

    @property
    def cells(self) -> int:
        """Rows × columns: the column span of a matrix, 1 for a 1-D dataset, the selected
        leaves of a compound (each selected top-level field counts once when ``leaves`` is
        empty, a whole record once when every field is selected)."""
        nrows = max(0, self.rows[1] - self.rows[0])
        if self.cols is not None:
            ncols = max(0, self.cols[1] - self.cols[0])
        elif self.leaves:
            ncols = len(self.leaves)
        elif self.fields is not None:
            ncols = len(self.fields)
        else:
            ncols = 1
        return nrows * ncols

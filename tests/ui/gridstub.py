"""``GridStub``: a stand-in for ``ui.grid.controller.GridController`` with the attributes and
methods ``DataGrid`` uses (contract 9, W2-C2), fed by ``tests.fakes.grid.FakeGrid``.

It is a small, honest controller: ``open`` asks the port, ``opened`` builds the axes, the column
layout (5.2 widths from ``cells.width_chars``) and the selection; ``viewport_changed`` requests
the missing tiles of the viewport (data, row-scale and column-scale sources) in one coalesced
visible request; arriving tiles are kept (no budget, no LRU: tests read few tiles) and their
rectangles reported through ``rectsDirty``; ``column_cells`` formats a tile column once with
``cells.format_column`` and slices it; references are located through the port and re-rendered
when their paths arrive. It logs the calls a test may count (:attr:`GridStub.calls`).

The real controller (W2-D) replaces it at the wave-2 integration; the view's tests use only
behaviour section 4.4.4 gives both.

Thread: UI.
"""

from __future__ import annotations

import collections
import math
import posixpath
from typing import Any, Final

from PySide6.QtCore import QObject, Signal

from tests.fakes.grid import FakeGrid
from tinyh5.core.scrollmap import Axis
from tinyh5.services.cells import (
    ERROR,
    LINK,
    NO_PATH,
    STYLE_MASK,
    NumberFormat,
    char_cells,
    format_column,
    tooltip,
    width_chars,
)
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.goto import GotoTarget
from tinyh5.services.grid_types import (
    GridOpened,
    GridTile,
    GridTiles,
    LocatedAddrs,
    ScaleSpec,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    AUTO_COLUMN_MAX_PX,
    CellMetrics,
    ColumnCells,
    ColumnLayout,
    GridSelection,
    Selection64,
    TileGeometry,
    TileKey,
)
from tinyh5.services.requests import Priority, ViewKey

__all__ = ["GridStub", "StubPaintTrace"]

_RIGHT_KINDS: Final = frozenset({"float", "int", "bitfield", "complex", "timedelta64", "bool"})
_FAILED_TEXT: Final = "⚠"


class StubPaintTrace:
    """4.4.4's ``PaintTrace``: the last ``capacity`` ``(part, started_ns, duration_ms)``."""

    def __init__(self, capacity: int = 512) -> None:
        self._ring: collections.deque[tuple[str, int, float]] = collections.deque(maxlen=capacity)

    def record(self, part: str, started_ns: int, duration_ms: float) -> None:
        self._ring.append((part, started_ns, duration_ms))

    def entries(self) -> list[tuple[str, int, float]]:
        return list(self._ring)


class GridStub(QObject):
    """The controller surface ``DataGrid`` reads and calls (UI thread)."""

    opened = Signal(object)
    phaseChanged = Signal(object)  # noqa: N815
    rectsDirty = Signal(object)  # noqa: N815
    headersDirty = Signal()  # noqa: N815
    warningsChanged = Signal(object)  # noqa: N815
    tileErrorsChanged = Signal(object)  # noqa: N815
    fatalError = Signal(object)  # noqa: N815
    sliceShown = Signal()  # noqa: N815
    selectionChanged = Signal(object)  # noqa: N815
    currentChanged = Signal(object)  # noqa: N815
    valueReady = Signal(object)  # noqa: N815
    valueFailed = Signal(object)  # noqa: N815
    copyFinished = Signal(object)  # noqa: N815

    def __init__(
        self,
        grid: FakeGrid,
        *,
        metrics: CellMetrics,
        view: ViewKey = ("grid", 0),
        fmt: NumberFormat | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.grid = grid
        self.metrics = metrics
        self.view = view
        self.fmt = fmt or NumberFormat()
        self.rows = Axis(0, metrics.row_px, 0)
        self.cols = Axis(0, 1, 0)
        self.layout = ColumnLayout(0, metrics.width_for(12))
        self.selection = Selection64(0, 0)
        #: Logged calls: ("viewport_changed", jump), ("set_viewport", (w, h)), ("move_column",
        #: delta), ("resize_column", delta), ("select_all", None), ("goto", target).
        self.calls: list[tuple[str, object]] = []
        self.file_id = 0
        self.path = ""
        self.gen = 0
        self._trace = StubPaintTrace()
        self._phase = "idle"
        self._opened: GridOpened | None = None
        self._view_px = (0, 0)
        self._tiles: dict[TileKey, GridTile] = {}
        self._failed: dict[TileKey, ErrorInfo] = {}
        self._inflight: set[TileKey] = set()
        self._texts: dict[tuple[TileKey, int], tuple[list[str], bytearray]] = {}
        self._paths: dict[int, str] = {}
        self._row_scale: ScaleSpec | None = None
        self._col_scale: ScaleSpec | None = None
        grid.opened.connect(self._on_opened)
        grid.tilesReady.connect(self._on_tiles)
        grid.pathsReady.connect(self._on_paths)
        grid.failed.connect(self._on_failed)

    # ------------------------------------------------------------------ state
    @property
    def phase(self) -> str:
        return self._phase

    @property
    def info(self) -> Any:
        return None if self._opened is None else self._opened.info

    @property
    def spec(self) -> Any:
        return None if self._opened is None else self._opened.spec

    @property
    def columns(self) -> tuple[ColumnSpec, ...]:
        return () if self._opened is None else self._opened.columns

    @property
    def paint_trace(self) -> StubPaintTrace:
        return self._trace

    def _set_phase(self, phase: str) -> None:
        self._phase = phase
        self.phaseChanged.emit(phase)

    # ------------------------------------------------------------------ dataset
    def open(self, file_id: int, path: str, state: object = None) -> None:
        """Open ``path`` of ``file_id`` (``state``, a saved view state, is not restored)."""
        del state
        self.close()
        self.file_id, self.path = file_id, path
        self._set_phase("opening")
        # A synchronous FakeGrid delivers ``opened`` inside this call.
        gen = self.grid.open(self.view, file_id, path)
        if self._opened is None:
            self.gen = gen

    def close(self) -> None:
        for tile in self._tiles.values():
            tile.release()
        self._tiles.clear()
        self._failed.clear()
        self._inflight.clear()
        self._texts.clear()
        self._paths.clear()
        if self._opened is not None:
            self.grid.bump(self.view)
        self._opened = None
        self._row_scale = self._col_scale = None
        self.rows = Axis(0, self.metrics.row_px, self._view_px[1])
        self.cols = Axis(0, 1, self._view_px[0])
        self.layout = ColumnLayout(0, self.metrics.width_for(12))
        self.selection = Selection64(0, 0)
        if self._phase != "idle":
            self._set_phase("idle")

    def _width(self, spec: ColumnSpec, header: tuple[str | None, str]) -> int:
        m = self.metrics
        chars = width_chars(spec, self.fmt)
        head = max(char_cells(header[0] or ""), char_cells(header[1]))
        return min(max(m.width_for(chars), m.width_for(head)), AUTO_COLUMN_MAX_PX)

    def _on_opened(self, op: GridOpened) -> None:
        current = self.grid.generation(self.view)
        if (
            op.view != self.view
            or op.gen != current
            or (op.file_id, op.path)
            != (
                self.file_id,
                self.path,
            )
        ):
            return
        self.gen = op.gen
        self._opened = op
        spec, geo = op.spec, op.geometry
        scales = {s.dim: s for s in op.scales if s.column is not None}
        self._row_scale = scales.get(spec.row_dim)
        self._col_scale = scales.get(spec.col_dim) if spec.col_dim is not None else None
        m = self.metrics
        if geo.kind == "record":
            widths = {
                i: self._width(col, (display_text(col.name), col.type_text))
                for i, col in enumerate(op.columns)
            }
            default = widths.get(0, m.width_for(12))
            self.layout = ColumnLayout(geo.ncols, default, widths)
        elif geo.kind == "matrix":
            chars = max(width_chars(op.columns[0], self.fmt), len(f"{max(geo.ncols - 1, 0):,}"))
            if self._col_scale is not None and self._col_scale.column is not None:
                chars = max(chars, self._col_scale.column.width_chars)
            default = min(m.width_for(chars), AUTO_COLUMN_MAX_PX)
            self.layout = ColumnLayout(geo.ncols, default)
        else:
            col = op.columns[0]
            default = self._width(col, (posixpath.basename(op.path), col.type_text))
            self.layout = ColumnLayout(max(geo.ncols, 1) if geo.nrows else geo.ncols, default)
        self.rows = Axis(geo.nrows, m.row_px, self._view_px[1])
        self.cols = Axis(self.layout.total_px, 1, self._view_px[0])
        self.selection = Selection64(geo.nrows, self.layout.visual_count)
        self.selection.click(0, 0)
        self._phase = "ready"
        self.opened.emit(op)
        self.phaseChanged.emit("ready")
        self.viewport_changed(jump=True)

    # ------------------------------------------------------------------ viewport
    def set_viewport(self, width_px: int, height_px: int) -> None:
        self.calls.append(("set_viewport", (width_px, height_px)))
        self._view_px = (width_px, height_px)
        self.rows.resize(view_px=height_px)
        self.cols.resize(view_px=width_px)

    def _runs(self) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        for _v, lg, _x, _w in self.layout.visible(self.cols.offset, self.cols.view_px):
            if runs and runs[-1][1] == lg:
                runs[-1] = (runs[-1][0], lg + 1)
            else:
                runs.append((lg, lg + 1))
        return runs

    def _scale_geometry(self, scale: ScaleSpec) -> TileGeometry:
        return TileGeometry.for_scale(scale.length)

    def needed(self) -> list[TileKey]:
        """Keys of the tiles under the viewport (data first, then scale sources)."""
        op = self._opened
        if op is None:
            return []
        rows = self.rows.visible_range()
        if rows[1] <= rows[0]:
            return []
        runs = self._runs()
        keys: list[TileKey] = []
        for run in runs:
            keys += op.geometry.tiles(rows, run, op.spec)
        if self._row_scale is not None:
            keys += self._scale_geometry(self._row_scale).tiles(rows, (0, 0), op.spec, source=1)
        if self._col_scale is not None:
            sg = self._scale_geometry(self._col_scale)
            for run in runs:
                keys += sg.tiles(rows, run, op.spec, source=2)
        return list(dict.fromkeys(keys))

    def viewport_changed(self, *, jump: bool) -> None:
        self.calls.append(("viewport_changed", jump))
        op = self._opened
        if op is None or self._phase != "ready":
            return
        missing = [k for k in self.needed() if k not in self._tiles and k not in self._failed]
        if not missing or set(missing) <= self._inflight:
            return
        self._inflight = set(missing)
        sources = []
        if self._row_scale is not None:
            sources.append((1, self._row_scale.path, self._scale_geometry(self._row_scale)))
        if self._col_scale is not None:
            sources.append((2, self._col_scale.path, self._scale_geometry(self._col_scale)))
        request = TileRequest(
            self.view,
            self.gen,
            self.file_id,
            self.path,
            op.spec,
            op.geometry,
            tuple(missing),
            tuple(sources),
        )
        self.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", self.view))

    # ------------------------------------------------------------------ deliveries
    def _rect_of(self, key: TileKey) -> tuple[int, int, int, int] | None:
        op = self._opened
        if op is None:
            return None
        if key.source == 0:
            return op.geometry.tile_rect(key)
        if key.source == 1 and self._row_scale is not None:
            r0, r1, _c0, _c1 = self._scale_geometry(self._row_scale).tile_rect(key)
            return (r0, r1, 0, op.geometry.ncols)
        return None

    def _on_tiles(self, delivered: GridTiles) -> None:
        if delivered.view != self.view or delivered.gen != self.gen or self._opened is None:
            delivered.release()
            return
        rects = []
        addrs: set[int] = set()
        headers = False
        for tile in delivered.tiles:
            self._inflight.discard(tile.key)
            old = self._tiles.pop(tile.key, None)
            if old is not None:
                old.release()
            self._tiles[tile.key] = tile
            headers = headers or tile.key.source == 2
            rect = self._rect_of(tile.key)
            if rect is not None:
                rects.append(rect)
            for refs in tile.refs.values():
                addrs.update(
                    ref.addr
                    for ref in refs
                    if ref.kind in ("object", "region")
                    and ref.addr >= 0
                    and ref.addr not in self._paths
                )
        for failure in delivered.failed:
            self._inflight.discard(failure.key)
            self._failed[failure.key] = failure.error
            rect = self._rect_of(failure.key)
            if rect is not None:
                rects.append(rect)
        if addrs:
            self.grid.locate(self.file_id, sorted(addrs))
        if headers:
            self.headersDirty.emit()
        if rects:
            self.rectsDirty.emit(tuple(rects))

    def _on_paths(self, located: LocatedAddrs) -> None:
        if located.file_id != self.file_id:
            return
        self._paths.update(dict(located.paths))
        for addr in located.missing:
            self._paths[addr] = NO_PATH
        rects = []
        for key, tile in self._tiles.items():
            if tile.refs:
                for local in tile.refs:
                    self._texts.pop((key, local), None)
                rect = self._rect_of(key)
                if rect is not None:
                    rects.append(rect)
        if rects:
            self.rectsDirty.emit(tuple(rects))

    def _on_failed(self, failed: Any) -> None:
        if failed.view == self.view and failed.op == "tiles":
            self._inflight.clear()

    # ------------------------------------------------------------------ cells
    def _spec_of(self, logical: int) -> ColumnSpec | None:
        cols = self.columns
        if not cols:
            return None
        return cols[logical] if len(cols) > 1 and logical < len(cols) else cols[0]

    def _column_tile(self, logical: int) -> int:
        geo = self._opened.geometry if self._opened is not None else None
        if geo is None or geo.kind == "plain":
            return 0
        if geo.kind == "matrix":
            return logical // geo.tile_cols
        for g, (c0, c1) in enumerate(geo.group_cols or ()):
            if c0 <= logical < c1:
                return g
        return 0

    def _formatted(
        self, tile: GridTile, local: int, spec: ColumnSpec
    ) -> tuple[list[str], bytearray]:
        cached = self._texts.get((tile.key, local))
        if cached is None:
            cached = format_column(
                tile.column(local),
                spec,
                self.fmt,
                lengths=tile.lengths.get(local),
                refs=tile.refs.get(local),
                paths=self._paths,
            )
            self._texts[(tile.key, local)] = cached
        return cached

    def _cell(self, row: int, logical: int) -> tuple[GridTile | None, int, int, TileKey | None]:
        """(tile, local column, row inside the tile, key) of a data cell."""
        op = self._opened
        if op is None or not 0 <= row < op.geometry.nrows:
            return None, 0, 0, None
        geo, spec = op.geometry, op.spec
        key = TileKey(
            0,
            (spec.row_dim, spec.col_dim),
            spec.index,
            row // geo.tile_rows,
            self._column_tile(logical),
        )
        r0, _r1, c0, _c1 = geo.tile_rect(key)
        return self._tiles.get(key), logical - c0, row - r0, key

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        del visual  # the stub keys its texts by logical column
        n = max(0, r1 - r0)
        texts: list[str | None] = [None] * n
        styles = bytearray(n)
        spec = self._spec_of(logical)
        right = spec is None or spec.kind in _RIGHT_KINDS
        op = self._opened
        if op is None or spec is None or n == 0:
            return ColumnCells(texts, styles, right)
        geo, s = op.geometry, op.spec
        tc = self._column_tile(logical)
        for tr in range(r0 // geo.tile_rows, (r1 - 1) // geo.tile_rows + 1):
            key = TileKey(0, (s.row_dim, s.col_dim), s.index, tr, tc)
            t0, t1, c0, _c1 = geo.tile_rect(key)
            a, b = max(r0, t0), min(r1, t1)
            if b <= a:
                continue
            if key in self._failed:
                texts[a - r0 : b - r0] = [_FAILED_TEXT] * (b - a)
                styles[a - r0 : b - r0] = bytes([ERROR]) * (b - a)
                continue
            tile = self._tiles.get(key)
            if tile is None:
                continue
            tt, ss = self._formatted(tile, logical - c0, spec)
            texts[a - r0 : b - r0] = tt[a - t0 : b - t0]
            styles[a - r0 : b - r0] = ss[a - t0 : b - t0]
        return ColumnCells(texts, styles, right)

    @property
    def row_label_width(self) -> int:
        """Width of the row-label column in the current number format (0 without a row
        scale), as ``GridController.row_label_width`` computes it."""
        scale = self._row_scale
        if scale is None or scale.column is None:
            return 0
        return min(self.metrics.width_for(width_chars(scale.column, self.fmt)), AUTO_COLUMN_MAX_PX)

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:
        scale = self._row_scale
        if scale is None or scale.column is None or self._opened is None:
            return None
        n = max(0, r1 - r0)
        texts: list[str | None] = [None] * n
        styles = bytearray(n)
        geo = self._scale_geometry(scale)
        dims = (self._opened.spec.row_dim, self._opened.spec.col_dim)
        for tr in range(r0 // geo.tile_rows, (max(r1, r0 + 1) - 1) // geo.tile_rows + 1):
            key = TileKey(1, dims, (), tr, 0)
            tile = self._tiles.get(key)
            if tile is None or n == 0:
                continue
            t0, t1, _c0, _c1 = geo.tile_rect(key)
            a, b = max(r0, t0), min(r1, t1)
            tt, ss = self._formatted(tile, 0, scale.column)
            texts[a - r0 : b - r0] = tt[a - t0 : b - t0]
            styles[a - r0 : b - r0] = ss[a - t0 : b - t0]
        return ColumnCells(texts, styles, scale.column.kind in _RIGHT_KINDS)

    def header(self, logical: int) -> tuple[str | None, str]:
        op = self._opened
        if op is None:
            return ("", "")
        spec = self._spec_of(logical)
        line2 = spec.type_text if spec is not None else ""
        if op.geometry.kind == "record" and spec is not None:
            return (display_text(spec.name), line2)
        if op.geometry.kind == "matrix":
            scale = self._col_scale
            if scale is None or scale.column is None:
                return (f"{logical:,}", line2)
            geo = self._scale_geometry(scale)
            key = TileKey(2, (op.spec.row_dim, op.spec.col_dim), (), logical // geo.tile_rows, 0)
            tile = self._tiles.get(key)
            if tile is None:
                return (None, line2)
            texts, _styles = self._formatted(tile, 0, scale.column)
            return (texts[logical - key.tr * geo.tile_rows], line2)
        return (display_text(posixpath.basename(op.path) or op.path), line2)

    def corner_text(self) -> str:
        op = self._opened
        if op is None:
            return ""
        spec = op.spec
        if len(spec.shape) <= 1:
            return "row"
        if self._row_scale is not None:
            return display_text(self._row_scale.name)
        labels = op.info.dim_labels
        if spec.row_dim < len(labels) and labels[spec.row_dim]:
            return display_text(labels[spec.row_dim])
        return f"dim {spec.row_dim}"

    # ------------------------------------------------------------------ cell queries
    def tooltip(self, row: int, logical: int) -> str | None:
        tile, local, i, key = self._cell(row, logical)
        if key is not None and key in self._failed:
            return self._failed[key].user_message
        spec = self._spec_of(logical)
        if tile is None or spec is None:
            return None
        lengths = tile.lengths.get(local)
        refs = tile.refs.get(local)
        ref = refs[i] if refs else None
        return tooltip(
            tile.column(local)[i],
            spec,
            self.fmt,
            where=f"row {row:,} · c{logical}",
            length=None if lengths is None or lengths[i] < 0 else int(lengths[i]),
            ref=ref,
            path=self._paths.get(ref.addr) if ref is not None else None,
        )

    def cell_flags(self, row: int, logical: int) -> int | None:
        tile, local, i, key = self._cell(row, logical)
        if key is not None and key in self._failed:
            return ERROR
        spec = self._spec_of(logical)
        if tile is None or spec is None:
            return None
        return self._formatted(tile, local, spec)[1][i]

    def reference(
        self, row: int, logical: int
    ) -> tuple[int, str, tuple[tuple[int, int], ...] | None] | None:
        flags = self.cell_flags(row, logical)
        if flags is None or flags & STYLE_MASK != LINK:
            return None
        tile, local, i, _key = self._cell(row, logical)
        refs = tile.refs.get(local) if tile is not None else None
        if not refs:
            return None
        ref = refs[i]
        path = self._paths.get(ref.addr)
        if not path:
            return None
        return (self.file_id, path, ref.bbox)

    # ------------------------------------------------------------------ commands
    def _announce(self, old_current: tuple[int, int]) -> None:
        if self.selection.current != old_current:
            self.currentChanged.emit(self.selection.current)
        self.selectionChanged.emit(self.grid_selection())

    def goto(self, target: GotoTarget) -> None:
        self.calls.append(("goto", target))
        old = self.selection.current
        self.rows.scroll_to_item(target.row, "center")
        v = old[1]
        if isinstance(target.column, int) and 0 <= target.column < self.layout.count:
            v = self.layout.visual(target.column) or 0
            x = self.layout.x(v)
            w = self.layout.width(target.column)
            if x < self.cols.offset or x + w > self.cols.offset + self.cols.view_px:
                self.cols.set_offset(x)
        self.selection.click(target.row, v)
        self.viewport_changed(jump=True)
        self._announce(old)

    def select_all(self) -> None:
        self.calls.append(("select_all", None))
        self.selection.select_all()
        self.selectionChanged.emit(self.grid_selection())

    def move_column(self, delta: int) -> None:
        self.calls.append(("move_column", delta))
        lay, sel = self.layout, self.selection
        old = sel.current
        r, v = old
        target = min(max(v + delta, 0), lay.visual_count - 1)
        if target == v:
            return
        lay.move(v, target)
        sel.current = (r, target)
        sel.collapse()
        self.cols.resize(count=lay.total_px)
        self.viewport_changed(jump=True)
        self._announce(old)

    def resize_column(self, delta_chars: int) -> None:
        self.calls.append(("resize_column", delta_chars))
        lay = self.layout
        logical = lay.logical(self.selection.current[1])
        step = math.ceil(self.metrics.advance)
        lay.set_width(logical, lay.width(logical) + delta_chars * step, user=True)
        self.cols.resize(count=lay.total_px)
        self.viewport_changed(jump=True)

    def grid_selection(self) -> GridSelection | None:
        op = self._opened
        box = self.selection.bounding()
        if op is None or box is None:
            return None
        cols = None
        if op.geometry.kind == "matrix":
            logicals = [self.layout.logical(v) for v in (box.c0, box.c1 - 1)]
            cols = (min(logicals), max(logicals) + 1)
        return GridSelection(op.spec, (box.r0, box.r1), cols, None, (), self.layout.reordered())

    def drop_tiles(self) -> None:
        for tile in self._tiles.values():
            tile.release()
        self._tiles.clear()
        self._texts.clear()
        self._inflight.clear()

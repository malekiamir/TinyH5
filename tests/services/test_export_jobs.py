"""``services.export_jobs`` (M5a contract 4.2.6, 3.6 #2-#5, 8.1.2): the worker's export steps run
in process on a real Slicer and file handle (as the worker runs them: ``plan_export``, then
``export_step`` until it returns False, then ``finish_export``; ``abort_export`` in a
``finally``), on the ci fixtures and ``tmp_path`` files. CSV equals Copy (the I/O copy of the
same rows, parsed back with ``csv``), the fill path equals the naive path byte for byte and reads
only written chunks, matrix fill groups through a fake ``TileMap`` (``core.slicer.PlaneTiles`` is
wave 1's other agent's: the gate checks the real one) equal ``tiles=None``, the chunk grid decodes
each chunk once per band (spied reads against the plan's estimate), variable-length text holds
bounded memory, NPY round-trips through ``np.load``, and the refusals, disk checks, part files,
the sync step and the cleanup job behave as 3.6 says."""

from __future__ import annotations

import csv
import errno
import functools
import hashlib
import io
import itertools
import math
import os
import random
import shutil
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore, property_trials
from tests.services.plain import assert_plain
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import BudgetExceededError, FileChangedError, TinyH5Error
from tinyh5.core.filehandle import FileHandle, open_file
from tinyh5.core.slicer import ReadRequest, ReadResult, Slicer
from tinyh5.core.util import KiB, MiB
from tinyh5.services import cells
from tinyh5.services import export_jobs as ej
from tinyh5.services import grid_jobs as gj
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.export_jobs import (
    NEVER_QUOTED,
    ExportState,
    abort_export,
    csv_line_texts,
    export_progress,
    export_step,
    finish_export,
    job_export_cleanup,
    npy_bands,
    npy_header,
    npy_refusal,
    plan_export,
)
from tinyh5.services.export_types import (
    EXPORT_STEP_CELLS,
    EXPORT_VLEN_FIRST_ROWS,
    DataExportDone,
    ExportScope,
    ExportSpec,
    part_path,
)
from tinyh5.services.grid_types import CopyRequest, CopyText, GridOpened
from tinyh5.services.gridgeom import CellRange, GridSelection, SliceSpec
from tinyh5.services.io_context import IoContext, job_open
from tinyh5.services.requests import Cancelled, CancelToken, Continue, Generations

VIEW = ("grid", 0)
csv.field_size_limit(1 << 30)  # zoo texts of up to 16 MB parse back


# ---------------------------------------------------------------------------------- rig
def token() -> CancelToken:
    return CancelToken(Generations(), VIEW, 0)


@dataclass
class Rig:
    """The grid's side (an ``IoContext``: open, Copy) and the worker's (its own Slicer and file
    handles) on one budget."""

    budget: MemoryBudget
    tmp: Path
    ctx: IoContext
    slicer: Slicer
    ids: dict[str, int] = field(default_factory=dict)
    handles: dict[str, FileHandle] = field(default_factory=dict)
    reads: list[ReadRequest] = field(default_factory=list)

    def open(self, path: Path | str) -> int:
        key = str(path)
        if key not in self.ids:
            self.ids[key] = len(self.ids) + 1
            job_open(self.ctx, token(), file_id=self.ids[key], path=key)
            self.handles[key] = open_file(key, self.budget)
        return self.ids[key]

    def grid(self, path: Path | str, dataset: str) -> GridOpened:
        file_id = self.open(path)
        opened = gj.job_grid_open(
            self.ctx, token(), view=VIEW, gen=0, file_id=file_id, path=dataset
        )
        assert isinstance(opened, GridOpened)
        return opened

    def handle(self, path: Path | str) -> FileHandle:
        self.open(path)
        return self.handles[str(path)]

    def spy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Record every request the worker's Slicer reads."""
        real = self.slicer.read

        def read(handle: FileHandle, request: ReadRequest) -> ReadResult:
            self.reads.append(request)
            return real(handle, request)

        monkeypatch.setattr(self.slicer, "read", read)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def rig(budget: MemoryBudget, tmp_path: Path) -> Iterator[Rig]:
    out = Rig(budget, tmp_path, IoContext(budget), Slicer(budget))
    try:
        yield out
    finally:
        out.ctx.close_all()
        out.slicer.close()
        for handle in out.handles.values():
            handle.close()
    assert budget.used() == 0


def spec_for(
    opened: GridOpened,
    out: Path,
    *,
    rows: tuple[int, int] | None = None,
    fmt: str = "csv",
    header: bool = True,
    row_label: str | None = "row",
    runs: tuple[tuple[int, int], ...] | None = None,
    spans: tuple[tuple[int, int], ...] | None = None,
    ranges: tuple[CellRange, ...] = (),
    row_spans: tuple[tuple[int, int], ...] | None = None,
    all_dims: bool = False,
    scope: ExportScope = "rows",
    export_id: int = 1,
    open_paths: tuple[str, ...] = (),
    slice_spec: SliceSpec | None = None,
    allowance: int = 0,
) -> ExportSpec:
    """The ExportSpec the dialog builds from a grid in file order (unless runs say otherwise)."""
    ss = opened.spec if slice_spec is None else slice_spec
    record = len(opened.columns) > 1 or bool(opened.columns and opened.columns[0].member)
    if ss.col_dim is not None and not record:
        ncols = ss.shape[ss.col_dim]
        columns: tuple[ColumnSpec, ...] = (opened.columns[0],)
        texts: tuple[str, ...] = ()
    elif record:
        ncols = len(opened.columns)
        columns = opened.columns
        texts = tuple(c.name for c in columns)
    else:
        ncols = 1
        columns = (opened.columns[0],)
        texts = (opened.info.name,)
    if runs is None:
        runs = ((0, ncols),)
    if record and runs != ((0, ncols),):
        logicals = [a + k for a, n in runs for k in range(n)]
        columns = tuple(opened.columns[i] for i in logicals)
        texts = tuple(c.name for c in columns)
    total = sum(n for _, n in runs)
    if spans is None:
        spans = ((0, total),)
    if row_spans is None:
        nrows = ss.shape[ss.row_dim] if ss.row_dim >= 0 else 1
        r0, r1 = rows if rows is not None else (0, nrows)
        row_spans = ((r0, r1),)
    return ExportSpec(
        export_id=export_id,
        path=opened.path,
        out_path=str(out),
        part_path=part_path(str(out), export_id, os.getpid()),
        open_paths=open_paths,
        fmt=fmt,  # type: ignore[arg-type]
        scope=scope,
        slice_spec=ss,
        row_spans=row_spans,
        col_spans=spans,
        col_runs=runs,
        ranges=ranges,
        columns=columns,
        header_texts=texts,
        row_label=row_label,
        header=header,
        precisions=tuple(None for _ in columns),
        all_dims=all_dims,
        allow_temporary_budget=allowance,
    )


def run(
    rig: Rig,
    path: Path | str,
    spec: ExportSpec,
    *,
    tiles: ej.TileMap | None = None,
    check: Callable[[], None] | None = None,
    on_step: Callable[[ExportState], None] | None = None,
) -> tuple[ExportState, DataExportDone]:
    """One export as the worker runs it."""
    handle = rig.handle(path)
    state = plan_export(rig.slicer, handle, spec, tiles=tiles)
    try:
        while export_step(state, rig.slicer, handle, check=check or (lambda: None)):
            if on_step is not None:
                on_step(state)
        done = finish_export(state)
    finally:
        abort_export(state)
    assert_plain(done, max_items=None)
    assert not os.path.exists(spec.part_path)
    return state, done


def read_csv(path: Path | str) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def header_of(
    path: Path | str, opened: GridOpened, dim: int, logicals: Sequence[int]
) -> tuple[str, ...]:
    """Copy with Headers' first line of matrix columns (the UI's ``_copy_header``): the
    canonical texts of the column dimension's loaded scale, else the logical index."""
    scale = next((s for s in opened.scales if s.dim == dim and s.column is not None), None)
    if scale is None or scale.column is None:
        return tuple(str(i) for i in logicals)
    values = np.asarray(h5_values(path, scale.path))
    return tuple(cells.copy_texts(values[i : i + 1], scale.column)[0] for i in logicals)


def copy_rows(
    rig: Rig,
    path: Path | str,
    opened: GridOpened,
    spec: ExportSpec,
) -> list[list[str]]:
    """The I/O copy (``job_grid_copy``, Copy with Headers when the spec has a header) of the
    spec's rows and columns, parsed back from its TSV."""
    ss = spec.slice_spec
    record = len(spec.columns) > 1 or bool(spec.columns[0].member)
    if ss.col_dim is not None and not record:
        logicals = tuple(a + k for a, n in spec.col_runs for k in range(n))
        columns = tuple(spec.columns[0] for _ in logicals)
        texts = header_of(path, opened, ss.col_dim, logicals) if spec.header else ()
        cols: tuple[int, int] | None = (min(logicals), max(logicals) + 1) if logicals else None
    else:
        logicals = tuple(range(len(spec.columns)))
        columns = spec.columns
        texts = spec.header_texts
        cols = None
    ranges = spec.ranges or tuple(
        CellRange(a, b, c0, c1) for a, b in spec.row_spans for c0, c1 in spec.col_spans
    )
    rows = (min(r.r0 for r in ranges), max(r.r1 for r in ranges))
    request = CopyRequest(
        view=VIEW,
        gen=0,
        file_id=opened.file_id,
        path=opened.path,
        selection=GridSelection(ss, rows, cols, None, (), False),
        columns=columns,
        column_index=logicals,
        ranges=ranges,
        headers=spec.header,
        header_texts=texts if spec.header else (),
        row_label=spec.row_label if spec.header else None,
        precisions=tuple(None for _ in columns),
    )
    job: Callable[..., object] = functools.partial(gj.job_grid_copy, request=request)
    while True:
        result = job(rig.ctx, token())
        if isinstance(result, Continue):
            job = result.next_job
            continue
        assert isinstance(result, CopyText)
        text = result.text
        result.release()
        return list(csv.reader(io.StringIO(text), delimiter="\t"))


def zoo_datasets(path: Path) -> list[str]:
    names: list[str] = []
    with h5py.File(path, "r") as f:

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                names.append("/" + name)

        f.visititems(visit)
    return names


def h5_values(path: Path | str, dataset: str, selection: Any = ()) -> Any:
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        return f[dataset][selection]


def written_chunks(path: Path | str, dataset: str) -> set[tuple[int, ...]]:
    """Chunk indices (offset // chunk extent) that hold data."""
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        d = f[dataset]
        chunks = d.chunks
        return {
            tuple(o // c for o, c in zip(d.id.get_chunk_info(i).chunk_offset, chunks, strict=True))
            for i in range(d.id.get_num_chunks())
        }


def chunks_of_read(
    request: ReadRequest, shape: tuple[int, ...], chunks: tuple[int, ...]
) -> list[tuple[int, ...]]:
    """The chunks a read's selection box touches."""
    items = request.selection if isinstance(request.selection, tuple) else (request.selection,)
    ranges: list[range] = []
    for d, item in enumerate(items):
        if isinstance(item, slice):
            start = item.start or 0
            stop = shape[d] if item.stop is None else item.stop
        elif item is None:
            start, stop = 0, shape[d]
        else:
            start, stop = int(item), int(item) + 1
        if stop <= start:
            return []
        ranges.append(range(start // chunks[d], (stop - 1) // chunks[d] + 1))
    return list(itertools.product(*ranges))


def sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(MiB), b""):
            digest.update(block)
    return digest.hexdigest()


def need_free(path: Path, nbytes: int) -> None:
    """Rule 61: a test that writes more than 100 MB skips without room."""
    free = shutil.disk_usage(path).free
    if free < nbytes + 1024**3:
        pytest.skip(f"needs {nbytes / 1e6:.0f} MB plus 1 GB free on disk, {free / 1e9:.1f} GB free")


class FakeTiles:
    """A ``TileMap`` from h5py's chunk listing (dims (0, 1) of a 2-D dataset)."""

    def __init__(self, path: Path | str, dataset: str, fill: object) -> None:
        with guard.allow_direct_reads(), h5py.File(path, "r") as f:
            d = f[dataset]
            self.tile_rows, self.tile_cols = d.chunks
            self.chunk_bytes = math.prod(d.chunks) * d.dtype.itemsize
        found = sorted(written_chunks(path, dataset))
        self.written_tiles = np.array(found, dtype=np.int64).reshape(-1, 2)
        self.fill = fill
        self.calls = 0

    def tiles_in(self, r0: int, r1: int, c0: int, c1: int) -> NDArray[np.int64]:
        self.calls += 1
        if r1 <= r0 or c1 <= c0:
            return np.zeros((0, 2), dtype=np.int64)
        tr0, tr1 = r0 // self.tile_rows, (r1 - 1) // self.tile_rows
        tc0, tc1 = c0 // self.tile_cols, (c1 - 1) // self.tile_cols
        w = self.written_tiles
        keep = (w[:, 0] >= tr0) & (w[:, 0] <= tr1) & (w[:, 1] >= tc0) & (w[:, 1] <= tc1)
        out: NDArray[np.int64] = w[keep]
        return out


# ---------------------------------------------------------------------------------- csv = copy
def test_csv_of_every_zoo_dataset_equals_copy(fixtures: FixtureStore, rig: Rig) -> None:
    """The first 100 rows of every zoo dataset with a grid: the CSV's fields (parsed with
    ``csv``) equal Copy with Headers' fields (the I/O copy's TSV parsed back), header line and
    row numbers included; both refuse alike where the values cannot be read."""
    zoo = fixtures.path("zoo", "zoo.h5")
    compared = refused = 0
    for name in zoo_datasets(zoo):
        try:
            opened = rig.grid(zoo, name)
        except TinyH5Error:
            continue
        ss = opened.spec
        if opened.info.is_empty or 0 in ss.shape:
            continue
        nrows = ss.shape[ss.row_dim] if ss.row_dim >= 0 else 1
        record = len(opened.columns) > 1 or bool(opened.columns[0].member)
        width = ss.shape[ss.col_dim] if ss.col_dim is not None and not record else 1
        width = len(opened.columns) if record else width
        rows = min(nrows, 100, max(1, gj.COPY_MAX_CELLS // max(1, width)))
        runs = ((0, min(width, gj.COPY_MAX_CELLS // rows)),)
        out = rig.tmp / "zoo.csv"
        spec = spec_for(opened, out, rows=(0, rows), runs=runs if not record else None)
        try:
            expected = copy_rows(rig, zoo, opened, spec)
        except TinyH5Error:
            with pytest.raises(TinyH5Error):
                run(rig, zoo, spec)
            refused += 1
            continue
        run(rig, zoo, spec)
        assert read_csv(out) == expected, name
        out.unlink()
        compared += 1
    assert compared >= 95
    assert refused <= 10


def test_never_quoted_kinds_hold_no_quote_characters(fixtures: FixtureStore, rig: Rig) -> None:
    """Every zoo text of the NEVER_QUOTED kinds is free of , " CR LF, so writing those fields
    as they are is valid CSV."""
    zoo = fixtures.path("zoo", "zoo.h5")
    seen: set[str] = set()
    for name in zoo_datasets(zoo):
        try:
            opened = rig.grid(zoo, name)
        except TinyH5Error:
            continue
        kinds = [c for c in opened.columns if c.kind in NEVER_QUOTED]
        if not kinds or opened.info.is_empty:
            continue
        shape = opened.info.shape or ()
        first = tuple(slice(0, min(s, 64)) for s in shape) or None
        try:  # one read per dataset (a wide compound has thousands of leaves)
            result = rig.slicer.read(rig.handle(zoo), ReadRequest(name, selection=first))
        except TinyH5Error:
            continue
        with result:
            for column in kinds:
                data = result.array
                for part in column.member_path:
                    data = data[part]
                values = cells.copy_texts(np.atleast_1d(np.asarray(data)).reshape(-1), column)
                for text in values:
                    assert not set(text) & {",", '"', "\r", "\n"}, (name, column.name, text)
                seen.add(column.kind)
    assert {"int", "float", "bool", "complex", "bitfield"} <= seen


def test_csv_line_texts_quotes_by_column() -> None:
    texts = csv_line_texts(
        [["1", "2"], ["a,b", 'say "hi"'], ["x\ny", "plain"], ["1,5", "2"]],
        [False, True, True, False],
    )
    assert texts == '1,"a,b","x\ny",1,5\n2,"say ""hi""",plain,2\n'
    assert csv_line_texts([], []) == ""
    assert csv_line_texts([[]], [True]) == ""
    assert csv_line_texts([["only"]], [True]) == "only\n"
    with pytest.raises(ValueError, match="quoting flags"):
        csv_line_texts([["a"]], [])
    with pytest.raises(ValueError, match="one text per line"):
        csv_line_texts([["a"], []], [True, True])
    rows = list(csv.reader(io.StringIO(texts)))
    assert rows[0][1:3] == ["a,b", "x\ny"]


def quoting_file(path: Path) -> None:
    """A compound with every kind that needs quoting, a row scale with commas and a header
    name with a comma."""
    enum = h5py.enum_dtype({"low, cold": 0, 'say "hi"': 1, "plain": 2}, basetype="i1")
    dt = np.dtype(
        [
            ("text", h5py.string_dtype()),
            ("fixed", "S12"),
            ("kind", enum),
            ("arr", "<i4", (3,)),
            ("seq", h5py.vlen_dtype(np.dtype("<i4"))),
            ("x,y", "<f8"),
        ]
    )
    data = np.zeros(4, dtype=dt)
    texts = ["a,b", 'quote "q"', "line\nbreak", "cr\rlf"]
    for i in range(4):
        data[i] = (texts[i], b"f,x" if i % 2 else b"plain", i % 3, (i, i + 1, i + 2), None, 0.5 * i)
        data["seq"][i] = np.arange(i + 1, dtype="<i4")
    with h5py.File(path, "w") as f:
        f["table"] = data
        scale = f.create_dataset(
            "labels",
            data=np.array(["r,0", "r1", 'r"2', "r\n3"], dtype=object),
            dtype=h5py.string_dtype(),
        )
        scale.make_scale("rows")
        f["table"].dims[0].attach_scale(scale)


def test_quoting_of_text_enums_arrays_headers_and_labels(rig: Rig) -> None:
    path = rig.tmp / "quote.h5"
    quoting_file(path)
    opened = rig.grid(path, "/table")
    out = rig.tmp / "q.csv"
    spec = spec_for(opened, out, row_label="rows")
    run(rig, path, spec)
    got = read_csv(out)
    assert got == copy_rows(rig, path, opened, spec)
    assert got[0] == ["rows", "text", "fixed", "kind", "arr", "seq", "x,y"]
    assert [row[0] for row in got[1:]] == ["r,0", "r1", 'r"2', "r\n3"]
    assert [row[1] for row in got[1:]] == ["a,b", 'quote "q"', "line\nbreak", "cr\rlf"]
    assert got[1][3] == "low, cold"
    assert got[2][3] == 'say "hi"'
    assert got[2][4] == "[1, 2, 3]"
    assert got[3][5] == "[0, 1, 2]"
    raw = out.read_bytes()
    assert b'"x,y"' in raw.split(b"\n")[0]
    assert b"\r\n" not in raw.replace(b"cr\rlf", b"")  # LF line ends, no CRLF
    assert not raw.startswith(b"\xef\xbb\xbf")  # no BOM


def test_selection_keeps_empty_fields_where_copy_has_them(fixtures: FixtureStore, rig: Rig) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    ranges = (CellRange(0, 10, 0, 2), CellRange(5, 20, 3, 5), CellRange(30, 31, 6, 7))
    spans = ((0, 2), (3, 5), (6, 7))
    runs = ((0, 2), (3, 2), (6, 1))
    out = rig.tmp / "sel.csv"
    spec = spec_for(
        opened,
        out,
        runs=runs,
        spans=spans,
        ranges=ranges,
        row_spans=((0, 20), (30, 31)),
        scope="selection",
    )
    state, done = run(rig, table, spec)
    got = read_csv(out)
    assert got == copy_rows(rig, table, opened, spec)
    assert got[1][3] == ""
    assert got[1][1] != ""
    assert got[-1][1:5] == ["", "", "", ""]
    assert got[-1][5] != ""  # row 30: only visible column 6 (ts) is selected
    assert done.rows == 21 == state.rows_done


@pytest.mark.parametrize(
    ("header", "row_label"), [(True, "row"), (False, "row"), (True, None), (False, None)]
)
def test_header_and_row_numbers_on_and_off(
    fixtures: FixtureStore, rig: Rig, header: bool, row_label: str | None
) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    out = rig.tmp / "h.csv"
    spec = spec_for(opened, out, rows=(100, 140), header=header, row_label=row_label)
    run(rig, table, spec)
    got = read_csv(out)
    assert len(got) == 40 + header
    full = copy_rows(rig, table, opened, spec_for(opened, out, rows=(100, 140)))
    for line, ref in zip(got[header:], full[1:], strict=True):
        assert line == (ref if row_label is not None else ref[1:])
    if header:
        assert got[0] == (full[0] if row_label is not None else full[0][1:])


def test_a_transposed_matrix_with_moved_columns(fixtures: FixtureStore, rig: Rig) -> None:
    """A chunked matrix as stored and transposed, with a run that leaves columns out."""
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/layouts/chunked_all_builtin")
    out = rig.tmp / "t.csv"
    for ss in (opened.spec, opened.spec.swapped()):
        n = ss.shape[ss.col_dim] if ss.col_dim is not None else 1
        spec = spec_for(opened, out, slice_spec=ss, rows=(3, 80), runs=((5, n - 10),))
        run(rig, zoo, spec)
        assert read_csv(out) == copy_rows(rig, zoo, opened, spec)


def scaled_matrix(path: Path, rows: int, cols: int) -> None:
    """A float matrix with a text scale on dim 1 (labels with commas) and a numeric one on
    dim 0."""
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "m",
            data=np.arange(rows * cols, dtype="<f4").reshape(rows, cols),
            chunks=(min(rows, 2), min(cols, 4096)),
        )
        names = np.array([f"c{i},{i % 7}" for i in range(cols)], dtype=object)
        col = f.create_dataset("cols", data=names, dtype=h5py.string_dtype())
        col.make_scale("cols")
        row = f.create_dataset("rows", data=np.arange(rows, dtype="<i8") * 10)
        row.make_scale("rows")
        f["m"].dims[1].attach_scale(col)
        f["m"].dims[0].attach_scale(row)


def test_column_scale_header_line_covers_every_column(rig: Rig) -> None:
    """The worker reads the column scale (never-shown columns too): the header line equals
    Copy with Headers' texts of a loaded column-scale tile, for reordered runs."""
    path = rig.tmp / "scaled.h5"
    scaled_matrix(path, 4, 3000)
    opened = rig.grid(path, "/m")
    scale = next(s for s in opened.scales if s.dim == 1)
    assert scale.column is not None
    names = h5_values(path, "/cols")
    expected_all = cells.copy_texts(np.asarray(names, dtype=object), scale.column)
    out = rig.tmp / "s.csv"
    runs = ((2000, 1000), (0, 1500))
    spec = spec_for(opened, out, runs=runs, row_label="rows")
    run(rig, path, spec)
    got = read_csv(out)
    logicals = [*range(2000, 3000), *range(1500)]
    assert got[0] == ["rows", *(expected_all[i] for i in logicals)]
    assert [line[0] for line in got[1:]] == ["0", "10", "20", "30"]
    handle = rig.handle(path)
    direct = gj.column_header_texts(rig.slicer, handle, "/m", opened.spec, logicals, pace=False)
    assert direct == [expected_all[i] for i in logicals]


def test_a_row_wider_than_one_step_is_written_in_pieces(rig: Rig) -> None:
    """70,000 columns: the header line and every row go out in pieces of at most
    EXPORT_STEP_CELLS cells, and parse back to the whole lines."""
    path = rig.tmp / "wide.h5"
    scaled_matrix(path, 3, 70_000)
    opened = rig.grid(path, "/m")
    out = rig.tmp / "wide.csv"
    spec = spec_for(opened, out, row_label="rows")
    state, _ = run(rig, path, spec)
    assert state.max_step_cells <= EXPORT_STEP_CELLS
    got = read_csv(out)
    assert len(got) == 4
    assert all(len(line) == 70_001 for line in got)
    values = h5_values(path, "/m")
    assert got[2][1:] == cells.copy_texts(values[1], opened.columns[0])
    assert got[0][1] == "c0,0"
    assert got[0][-1] == "c69999,6"


# ---------------------------------------------------------------------------------- fill path
def test_fill_path_of_series_1e9_equals_the_naive_path(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows 0..10^7 of ``/series_1e9``: the fill path (unwritten chunks from the fill's text,
    no read) gives the naive path's bytes exactly, and reads only rows of written runs."""
    need_free(rig.tmp, 260 * MiB)
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/series_1e9")
    out = rig.tmp / "series.csv"
    spec = spec_for(opened, out, rows=(0, 10_000_000))
    rig.spy(monkeypatch)
    state, done = run(rig, sparse, spec)
    fast = sha(out)
    size = out.stat().st_size
    out.unlink()
    assert size == done.nbytes == 127_615_190  # EX3's 127,615,175 + the 15-byte header
    handle = rig.handle(sparse)
    runs = rig.slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
    assert runs is not None
    written = runs.written.tolist()
    assert rig.reads
    for request in rig.reads:
        sel = request.selection
        assert isinstance(sel, tuple)
        assert isinstance(sel[0], slice)
        assert request.use_cache is False
        assert any(a <= sel[0].start and sel[0].stop <= b for a, b in written), sel
    assert len(rig.reads) == 2  # bands of two 4 MiB chunks: the four written chunks of 0..10^7
    assert state.decode_bytes == 4 * 4 * MiB
    rig.reads.clear()
    monkeypatch.setattr(rig.slicer, "fill_runs", lambda *_args, **_kwargs: None)
    _, naive = run(rig, sparse, spec)
    assert naive.nbytes == size
    assert sha(out) == fast
    out.unlink()


def test_matrix_fill_groups_read_only_written_chunks(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/sparse`` rows 0..2,048: with a TileMap the export reads only written chunks (fill
    groups and fill bands are never read) and writes the bytes ``tiles=None`` writes, as NPY
    and as CSV (rows 1000..1100 cross a chunk row)."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/sparse")
    shape, chunks = opened.info.shape, opened.info.chunks
    assert shape is not None
    assert chunks is not None
    written = written_chunks(sparse, "/sparse")
    tiles = FakeTiles(sparse, "/sparse", np.float64(-1.0))
    rig.spy(monkeypatch)
    cases = (
        ("npy", (0, 2048), ((0, 2048),)),
        ("csv", (1000, 1100), ((0, 600), (1100, 400))),  # 100,000 cells: Copy's limit
    )
    for fmt, rows, runs in cases:
        out = rig.tmp / f"sparse.{fmt}"
        spec = spec_for(opened, out, rows=rows, runs=runs, fmt=fmt)
        rig.reads.clear()
        state, _ = run(rig, sparse, spec, tiles=tiles)
        listed = sha(out)
        decoded = [c for r in rig.reads for c in chunks_of_read(r, shape, chunks)]
        assert decoded
        assert set(decoded) <= written, (fmt, set(decoded) - written)
        assert len(decoded) * state.chunk_bytes == state.decode_bytes
        assert tiles.calls > 0
        rig.reads.clear()
        _, _ = run(rig, sparse, spec, tiles=None)
        assert sha(out) == listed, fmt
        everything = {c for r in rig.reads for c in chunks_of_read(r, shape, chunks)}
        assert everything - written  # tiles=None reads unwritten chunks too
        if fmt == "npy":
            loaded = np.load(out, mmap_mode="r")
            assert loaded.shape == (2048, 2048)
            np.testing.assert_array_equal(
                loaded[:5, :5], h5_values(sparse, "/sparse", np.s_[:5, :5])
            )
            assert loaded[1500, 100] == -1.0
            del loaded
        else:
            assert read_csv(out) == copy_rows(rig, sparse, opened, spec)
        out.unlink()


def test_one_row_of_a_million_columns_in_bounded_groups(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row of ``/grid_1e10x1e6`` as NPY (8 MB): read groups of at most 2^16 columns, the
    unwritten chunk columns written from the fill, no per-column tuple beyond one group."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/grid_1e10x1e6")
    tiles = FakeTiles(sparse, "/grid_1e10x1e6", np.int64(-1))
    out = rig.tmp / "row.npy"
    spec = spec_for(opened, out, rows=(0, 1), fmt="npy")
    rig.spy(monkeypatch)
    state, done = run(rig, sparse, spec, tiles=tiles)
    loaded = np.load(out)
    assert loaded.shape == (1, 1_000_000)
    assert loaded.dtype == np.int64
    expected = h5_values(sparse, "/grid_1e10x1e6", np.s_[0:1, 0:1024])
    np.testing.assert_array_equal(loaded[:, :1024], expected)
    tail = h5_values(sparse, "/grid_1e10x1e6", np.s_[0:1, 999424:])
    np.testing.assert_array_equal(loaded[:, 999424:], tail)
    assert (loaded[:, 1024:999424] == -1).all()
    assert len(rig.reads) == 2  # the two written chunk columns of row 0
    for request in rig.reads:
        sel = request.selection
        assert isinstance(sel, tuple)
        assert isinstance(sel[1], slice)
        assert sel[1].stop - sel[1].start <= EXPORT_STEP_CELLS
    assert done.nbytes == out.stat().st_size
    assert state.decode_bytes == 2 * 1024 * 1024 * 8
    # tiles=None counts every one of the 977 chunk columns as written: the decode limit refuses
    with pytest.raises(TinyH5Error, match="would decode about"):
        run(rig, sparse, spec, tiles=None)
    assert not out.with_name(Path(spec.part_path).name).exists()


# ---------------------------------------------------------------------------------- chunk grid
def test_bigchunk_bands_decode_each_chunk_once(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/bigchunk_128m`` (4096² chunks of 128 MiB): 4096-row bands, each chunk of a band read
    once, a read step's decode at most max(8 MiB, one chunk)."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/bigchunk_128m")
    shape, chunks = opened.info.shape, opened.info.chunks
    assert shape is not None
    assert chunks is not None
    out = rig.tmp / "big.csv"
    spec = spec_for(opened, out, rows=(0, 8192), runs=((0, 64),))
    rig.spy(monkeypatch)
    state, _ = run(rig, sparse, spec)
    assert state.band_rows == 4096
    per_read = [chunks_of_read(r, shape, chunks) for r in rig.reads]
    assert per_read == [[(0, 0)], [(1, 0)]]
    assert state.decode_bytes == 2 * state.chunk_bytes == 2 * 128 * MiB
    assert state.max_read_decode <= max(8 * MiB, state.chunk_bytes)
    assert state.max_step_cells <= EXPORT_STEP_CELLS
    got = read_csv(out)
    assert len(got) == 8193
    values = h5_values(sparse, "/bigchunk_128m", np.s_[4090:4100, 0:64])
    assert got[4091][1:] == cells.copy_texts(values[0], opened.columns[0])


def odd_chunk_file(path: Path, rows: int, written_rows: int) -> None:
    """2,000 × 20,000 float64 with (196, 391) chunks; only the first ``written_rows`` rows are
    written (in chunk-row blocks, gzip 1)."""
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "m",
            shape=(rows, 20_000),
            dtype="<f8",
            chunks=(196, 391),
            compression="gzip",
            compression_opts=1,
        )
        for r0 in range(0, written_rows, 196):
            r1 = min(written_rows, r0 + 196)
            block = np.arange(r0, r1, dtype="<f8")[:, None] * 0.5 + np.arange(20_000) % 97
            d[r0:r1] = block


def test_odd_chunks_decode_what_the_plan_estimates(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(196, 391) chunks under 8 MiB bands of 52 rows: each chunk row decoded once per band;
    the spied reads' chunk decodes equal the plan's estimate, every read step decodes at most
    8 MiB, and the NPY equals the data."""
    path = rig.tmp / "odd.h5"
    odd_chunk_file(path, 2000, 588)
    opened = rig.grid(path, "/m")
    out = rig.tmp / "odd.npy"
    spec = spec_for(opened, out, rows=(0, 400), fmt="npy")
    rig.spy(monkeypatch)
    state, _ = run(rig, path, spec)
    assert state.band_rows == 52
    decodes = [c for r in rig.reads for c in chunks_of_read(r, (2000, 20_000), (196, 391))]
    assert len(decodes) == 9 * 52 == 468
    assert len(decodes) * state.chunk_bytes == state.decode_bytes
    assert state.max_read_decode <= 8 * MiB
    loaded = np.load(out, mmap_mode="r")
    for rows in (np.s_[0:3], np.s_[195:198], np.s_[397:400]):
        np.testing.assert_array_equal(loaded[rows], h5_values(path, "/m", rows))
    del loaded
    out.unlink()


def test_the_decode_limit_refuses_wide_chunk_exports(rig: Rig) -> None:
    """100,000² float64 with (196, 391) chunks, 1,000 rows of every column: 10-row bands decode
    every chunk 20 times (16 GB for 800 MB of values): refused before any part file exists."""
    path = rig.tmp / "wide_chunks.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", shape=(100_000, 100_000), dtype="<f8", chunks=(196, 391))
    opened = rig.grid(path, "/m")
    out = rig.tmp / "never.csv"
    spec = spec_for(opened, out, rows=(0, 1000))
    with pytest.raises(TinyH5Error) as caught:
        run(rig, path, spec)
    assert caught.value.user_message.startswith("Exporting these rows would decode about ")
    assert caught.value.user_message.endswith(
        "because the dataset's chunks are wider than one step can hold."
    )
    assert caught.value.hint == "Export fewer columns or a smaller range of rows."
    assert not os.path.exists(spec.part_path)
    assert not out.exists()
    # with a map of the (unwritten) tiles nothing is read: all fill, accepted
    tiles_spec = spec_for(opened, out, rows=(0, 3), runs=((0, 2000),))
    empty = FakeTiles(path, "/m", np.float64(0.0))
    state, _ = run(rig, path, tiles_spec, tiles=empty)
    assert state.decode_bytes == 0
    assert state.read_steps == 0
    assert read_csv(out)[2][1:4] == ["0.0", "0.0", "0.0"]


# ---------------------------------------------------------------------------------- vlen text
def test_variable_length_text_holds_bounded_memory(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """400 strings of 64 KiB with a 48 MiB budget: the first band reads at most 256 rows, later
    bands shrink from the measured estimate, refused text reservations halve the step, the
    peak of read_scratch stays within the budget, and the CSV holds every string."""
    path = rig.tmp / "vlen.h5"
    rng = random.Random(5)
    strings = ["".join(rng.choices("abcdefgh", k=64 * KiB - 10)) + f"#{i:05d}" for i in range(400)]
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "s", data=np.array(strings, dtype=object), dtype=h5py.string_dtype(), chunks=(64,)
        )
    small = MemoryBudget(48 * MiB)
    worker = Slicer(small)
    handle = open_file(path, small)
    grid = rig.grid(path, "/s")
    out = rig.tmp / "vlen.csv"
    spec = spec_for(grid, out)
    rows_read: list[int] = []
    real = worker.read

    def read(h: FileHandle, request: ReadRequest) -> ReadResult:
        sel = request.selection
        assert isinstance(sel, tuple)
        assert isinstance(sel[0], slice)
        rows_read.append(sel[0].stop - sel[0].start)
        return real(h, request)

    monkeypatch.setattr(worker, "read", read)
    state = plan_export(worker, handle, spec, tiles=None)
    try:
        while export_step(state, worker, handle, check=lambda: None):
            pass
        finish_export(state)
    finally:
        abort_export(state)
        worker.close()
        handle.close()
    assert rows_read[0] <= EXPORT_VLEN_FIRST_ROWS
    assert max(rows_read[1:]) <= 8 * MiB // (64 * KiB) + 1
    assert state.step_cells < EXPORT_STEP_CELLS
    assert small.peak(READ_SCRATCH) <= small.total
    assert small.used() == 0
    got = read_csv(out)
    assert [line[1] for line in got[1:]] == strings


def test_a_refused_single_cell_fails_with_a_raise_and_a_raise_lets_it_through(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    out = rig.tmp / "r.csv"
    spec = spec_for(opened, out, rows=(0, 50))
    monkeypatch.setattr(ej, "_take_text_room", lambda _state, _cells: False)
    with pytest.raises(BudgetExceededError) as caught:
        run(rig, table, spec)
    assert caught.value.required_raise is not None
    assert caught.value.required_raise > 0
    assert not os.path.exists(spec.part_path)
    monkeypatch.undo()
    refusals = [False, False, False]
    real = ej._take_text_room

    def once(state: ExportState, cells_: int) -> bool:
        return refusals.pop() if refusals else real(state, cells_)

    monkeypatch.setattr(ej, "_take_text_room", once)
    state, _ = run(rig, table, spec)
    assert state.step_cells == EXPORT_STEP_CELLS // 8
    assert read_csv(out) == copy_rows(rig, table, opened, spec)


def test_a_read_refused_for_memory_halves_the_band(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/series_1e9")
    out = rig.tmp / "half.csv"
    spec = spec_for(opened, out, rows=(0, 100_000))
    real = rig.slicer.read
    sizes: list[int] = []

    def read(handle: FileHandle, request: ReadRequest) -> ReadResult:
        sel = request.selection
        assert isinstance(sel, tuple)
        assert isinstance(sel[0], slice)
        n = sel[0].stop - sel[0].start
        sizes.append(n)
        if n > 30_000:
            raise BudgetExceededError(n * 8, 0, account=READ_SCRATCH)
        return real(handle, request)

    monkeypatch.setattr(rig.slicer, "read", read)
    state, _ = run(rig, sparse, spec)
    assert sizes[:3] == [100_000, 50_000, 25_000]
    assert state.band_limit == 25_000
    assert read_csv(out) == copy_rows(rig, sparse, opened, spec)

    def refuse(handle: FileHandle, request: ReadRequest) -> ReadResult:
        exc = BudgetExceededError(8, 0, account=READ_SCRATCH)
        exc.required_raise = 8
        raise exc

    monkeypatch.setattr(rig.slicer, "read", refuse)
    with pytest.raises(BudgetExceededError):
        run(rig, sparse, spec_for(opened, out, rows=(5, 6)))
    assert not os.path.exists(spec.part_path)


# ---------------------------------------------------------------------------------- npy
NPY_ONE_D = [
    "/dtypes/float64",
    "/dtypes/be_f8",
    "/dtypes/be_i4",
    "/dtypes/float16",
    "/dtypes/complex128",
    "/dtypes/complex64_native",
    "/dtypes/be_c16",
    "/dtypes/enum_i1",
    "/dtypes/enum_u16",
    "/dtypes/bool",
    "/dtypes/fixed_ascii",
    "/dtypes/fixed_utf8",
    "/dtypes/bitfield16",
    "/dtypes/be_bitfield16",
    "/dtypes/datetime64_opaque",
    "/dtypes/timedelta64_opaque",
    "/dtypes/opaque16",
    "/dtypes/array_3x4",
    "/dtypes/uint64",
]


def native(values: Any) -> NDArray[Any]:
    arr = np.asarray(values)
    dt = np.lib.format.drop_metadata(arr.dtype)
    base = dt.subdtype[0] if dt.subdtype is not None else dt
    if base.byteorder not in ("=", "|") and not base.isnative:
        base = base.newbyteorder("=")
    return arr.astype(base)


def test_npy_round_trips_of_one_dimensional_types(fixtures: FixtureStore, rig: Rig) -> None:
    """1-D datasets of every kind NPY holds: native byte order, no metadata (no UserWarning),
    enums as their base integers, fixed strings as bytes, arrays with their element shape."""
    zoo = fixtures.path("zoo", "zoo.h5")
    for name in NPY_ONE_D:
        opened = rig.grid(zoo, name)
        out = rig.tmp / "one.npy"
        spec = spec_for(opened, out, fmt="npy")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run(rig, zoo, spec)
            loaded = np.load(out)
        expected = native(h5_values(zoo, name))
        assert loaded.dtype == expected.dtype, name
        assert loaded.dtype.isnative or loaded.dtype.itemsize == 1 or loaded.dtype.kind in "SV"
        assert loaded.dtype.metadata is None
        assert loaded.shape == expected.shape, name
        if expected.dtype.kind == "V":
            assert loaded.tobytes() == expected.tobytes()
        else:
            np.testing.assert_array_equal(loaded, expected, err_msg=name)
        out.unlink()


def test_npy_of_matrix_columns_in_visible_order(fixtures: FixtureStore, rig: Rig) -> None:
    """Reordered and hidden runs of a chunked matrix, also transposed."""
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/layouts/chunked_all_builtin")
    data = h5_values(zoo, "/layouts/chunked_all_builtin")
    runs = ((200, 50), (0, 100), (150, 20))
    logicals = [*range(200, 250), *range(100), *range(150, 170)]
    out = rig.tmp / "m.npy"
    spec = spec_for(opened, out, fmt="npy", rows=(10, 150), runs=runs)
    run(rig, zoo, spec)
    np.testing.assert_array_equal(np.load(out), data[10:150][:, logicals])
    swapped = opened.spec.swapped()
    spec = spec_for(opened, out, fmt="npy", slice_spec=swapped, rows=(7, 290), runs=((3, 100),))
    run(rig, zoo, spec)
    np.testing.assert_array_equal(np.load(out), data.T[7:290, 3:103])


def test_npy_of_compound_leaves_with_dotted_and_duplicate_names(
    fixtures: FixtureStore, rig: Rig
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/dtypes/compound_nested")
    out = rig.tmp / "c.npy"
    numeric = [c.index for c in opened.columns if npy_refusal([c]) is None]
    assert len(numeric) < len(opened.columns)  # a text leaf is hidden for NPY
    runs = tuple((i, 1) for i in numeric)
    run(rig, zoo, spec_for(opened, out, fmt="npy", runs=runs, spans=((0, len(numeric)),)))
    loaded = np.load(out)
    raw = h5_values(zoo, "/dtypes/compound_nested")
    assert loaded.dtype.names == tuple(opened.columns[i].name for i in numeric)
    assert "pos.x" in (loaded.dtype.names or ())
    np.testing.assert_array_equal(loaded["pos.x"], raw["pos"]["x"])
    path = rig.tmp / "dup.h5"
    inner = np.dtype([("b", "<i4")])
    dt = np.dtype([("a", inner), ("a.b", "<f8"), ("温度", "<f4")])
    data = np.zeros(5, dtype=dt)
    data["a"]["b"] = np.arange(5)
    data["a.b"] = np.arange(5) * 0.5
    data["温度"] = np.arange(5) + 20
    with h5py.File(path, "w") as f:
        f["t"] = data
    dup = rig.grid(path, "/t")
    # hide nothing, but put the second leaf first
    spec = spec_for(dup, out, fmt="npy", runs=((1, 1), (0, 1), (2, 1)), rows=(1, 4))
    run(rig, path, spec)
    head = out.read_bytes()[:8]
    assert head[6:8] == b"\x03\x00"  # "温度" is not Latin-1: version 3.0
    loaded = np.load(out)
    assert loaded.dtype.names == ("a.b", "a.b~2", "温度")
    np.testing.assert_array_equal(loaded["a.b"], data["a.b"][1:4])
    np.testing.assert_array_equal(loaded["a.b~2"], data["a"]["b"][1:4])
    np.testing.assert_array_equal(loaded["温度"], data["温度"][1:4])


def test_npy_header_versions() -> None:
    for dtype, shape, version in (
        (np.dtype("<f8"), (10,), 1),
        (np.dtype([("温度", "<f4")]), (3,), 3),
        (np.dtype([(f"field_with_a_long_name_{i:05d}", "<f4") for i in range(2600)]), (2,), 2),
        (np.dtype([("x", "<i2")]), (), 1),
    ):
        header = npy_header(dtype, shape)
        assert header[:6] == b"\x93NUMPY"
        assert header[6] == version
        assert header[7] == 0
        assert len(header) % 64 == 0
        assert header.endswith(b"\n")
        data = np.zeros(shape, dtype=dtype)
        buf = io.BytesIO(header + data.tobytes())
        loaded = np.load(buf, max_header_size=1 << 20)  # numpy refuses > 10,000 by default
        assert loaded.dtype == dtype
        assert loaded.shape == shape
    tagged = h5py.enum_dtype({"a": 0, "b": 1}, basetype="i1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert b"'|i1'" in npy_header(tagged, (4,))


def test_npy_with_a_header_over_65535_bytes(rig: Rig) -> None:
    path = rig.tmp / "many.h5"
    # HDF5 keeps a datatype message under 64 KiB; names of control characters take 1 byte each
    # there and 4 in the NPY header's repr ("\\x01"), so the header passes 65,535 bytes
    dt = np.dtype([("\x01" * 16 + f"{i:04d}", "<i2") for i in range(900)])
    data = np.zeros(3, dtype=dt)
    data[dt.names[0]] = [1, 2, 3]  # type: ignore[index]
    with h5py.File(path, "w") as f:
        f["t"] = data
    opened = rig.grid(path, "/t")
    out = rig.tmp / "many.npy"
    run(rig, path, spec_for(opened, out, fmt="npy"))
    assert out.read_bytes()[6:8] == b"\x02\x00"
    loaded = np.load(out, max_header_size=1 << 20)
    assert len(loaded.dtype.names or ()) == 900
    np.testing.assert_array_equal(loaded[dt.names[0]], [1, 2, 3])  # type: ignore[index]


def test_npy_of_scalars_and_all_dimensions(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    out = rig.tmp / "s.npy"
    for name in ("/shapes/scalar_f8", "/shapes/scalar_compound"):
        opened = rig.grid(zoo, name)
        run(rig, zoo, spec_for(opened, out, fmt="npy"))
        loaded = np.load(out)
        assert loaded.shape == ()
        expected = h5_values(zoo, name)
        if loaded.dtype.names:
            assert loaded.dtype.names == expected.dtype.names
            for leaf in loaded.dtype.names:
                assert loaded[leaf] == expected[leaf]
        else:
            assert loaded == expected
    for cap in (8 * MiB, 4 * KiB, 100):  # one slab, slabs along axis 0, slabs deeper down
        monkeypatch.setattr(ej, "EXPORT_BAND_BYTES", cap)
        for name in ("/shapes/five_d", "/netcdf/temperature", "/shapes/six_d"):
            opened = rig.grid(zoo, name)
            spec = spec_for(opened, out, fmt="npy", all_dims=True)
            state, done = run(rig, zoo, spec)
            expected = h5_values(zoo, name)
            loaded = np.load(out)
            assert loaded.shape == expected.shape
            np.testing.assert_array_equal(loaded, expected)
            assert done.rows == expected.shape[0] == state.rows_done
            if cap == 100 and name == "/shapes/five_d":  # contiguous: slabs of single rows
                assert state.read_steps > 10


def test_npy_of_zero_size_data(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    for name, shape in (
        ("/shapes/zero_1d", (0,)),
        ("/shapes/zero_cols", (5, 0)),
        ("/shapes/zero_compound", (0,)),
    ):
        opened = rig.grid(zoo, name)
        out = rig.tmp / "z.npy"
        run(rig, zoo, spec_for(opened, out, fmt="npy"))
        assert np.load(out).shape == shape
        csv_out = rig.tmp / "z.csv"
        run(rig, zoo, spec_for(opened, csv_out))
        lines = read_csv(csv_out)
        assert len(lines) == 1 + shape[0]


def test_npy_refusals(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    texts = {}
    for name in (
        "/dtypes/vlen_utf8",
        "/dtypes/vlen_int32",
        "/dtypes/obj_refs",
        "/dtypes/region_refs",
    ):
        opened = rig.grid(zoo, name)
        texts[name] = npy_refusal(opened.columns)
        with pytest.raises(TinyH5Error) as caught:
            run(rig, zoo, spec_for(opened, rig.tmp / "x.npy", fmt="npy"))
        assert caught.value.user_message == texts[name]
    assert texts["/dtypes/vlen_utf8"] == (
        "NPY cannot hold variable-length strings ('values'); export as CSV or hide that column."
    )
    assert texts["/dtypes/vlen_int32"] == (
        "NPY cannot hold variable-length sequences ('values'); export as CSV or hide that column."
    )
    assert "object references" in str(texts["/dtypes/obj_refs"])
    assert "region references" in str(texts["/dtypes/region_refs"])
    refs = rig.grid(zoo, "/dtypes/compound_refs")
    text = npy_refusal(refs.columns)
    assert text is not None
    assert "('obj')" in text
    assert npy_refusal(rig.grid(zoo, "/dtypes/compound_simple").columns) is None
    table = rig.grid(fixtures.path("big_table", "big_table.h5"), "/table")
    assert npy_refusal(table.columns) == (
        "NPY cannot hold variable-length strings ('note'); export as CSV or hide that column."
    )
    without_note = spec_for(
        table, rig.tmp / "t.npy", fmt="npy", runs=((0, 5), (6, 1)), spans=((0, 6),), rows=(0, 10)
    )
    run(rig, fixtures.path("big_table", "big_table.h5"), without_note)
    assert np.load(rig.tmp / "t.npy").dtype.names == ("id", "value", "flag", "kind", "code", "ts")
    ragged = spec_for(
        table,
        rig.tmp / "t.npy",
        fmt="npy",
        runs=((0, 2),),
        ranges=(CellRange(0, 5, 0, 1), CellRange(3, 8, 1, 2)),
        row_spans=((0, 8),),
        scope="selection",
    )
    with pytest.raises(TinyH5Error, match="NPY needs a rectangular selection"):
        run(rig, fixtures.path("big_table", "big_table.h5"), ragged)


def test_npy_bands_cover_c_order_exactly_once() -> None:
    rng = random.Random(1234)
    for _ in range(property_trials()):
        ndim = rng.randint(1, 4)
        shape = tuple(rng.randint(1, 7) for _ in range(ndim))
        chunks = tuple(rng.randint(1, s) for s in shape) if rng.random() < 0.7 else None
        itemsize = rng.choice((1, 2, 8, 24))
        cap = rng.randint(1, math.prod(shape) * itemsize + 8)
        order = np.arange(math.prod(shape)).reshape(shape)
        covered: list[int] = []
        for slab in npy_bands(shape, chunks, itemsize, cap):
            part = order[slab]
            covered.extend(np.asarray(part).ravel().tolist())
            assert part.size * itemsize <= max(cap, itemsize), (shape, chunks, cap, slab)
            ints = [i for i, item in enumerate(slab) if isinstance(item, int)]
            assert ints == list(range(len(ints)))  # leading axes fixed, the rest are slices
            for d, item in enumerate(slab[len(ints) + 1 :], start=len(ints) + 1):
                assert isinstance(item, slice)
                assert (item.start, item.stop) == (0, shape[d])
            if chunks is not None and len(ints) < ndim:
                k = len(ints)
                s = slab[k]
                assert isinstance(s, slice)
                assert s.start // chunks[k] == (s.stop - 1) // chunks[k] or (
                    s.start % chunks[k] == 0 and (s.stop % chunks[k] == 0 or s.stop == shape[k])
                )
        assert covered == list(range(math.prod(shape))), (shape, chunks, itemsize, cap)
    assert list(npy_bands((), None, 8, 1)) == [()]
    assert list(npy_bands((3, 0), (1, 1), 8, 100)) == []
    lazy = npy_bands((10**10, 10**6), (1024, 1024), 8, 8 * MiB)
    first = next(lazy)
    assert first == (slice(0, 1), slice(0, 10**6))


# ---------------------------------------------------------------------------------- checks
def test_same_file_refusal_and_missing_open_paths(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/dtypes/float64")
    other = rig.tmp / "other.h5"
    with h5py.File(other, "w") as f:
        f["x"] = np.arange(3)
    link = rig.tmp / "linked.h5"
    os.link(other, link)
    for target, paths in ((zoo, ()), (link, (str(other),))):
        spec = spec_for(opened, Path(target), open_paths=paths)
        with pytest.raises(TinyH5Error) as caught:
            run(rig, zoo, spec)
        assert caught.value.user_message == (
            f"'{Path(target).name}' is an open HDF5 file; choose another name."
        )
        assert not os.path.exists(spec.part_path)
    fresh = rig.tmp / "fresh.csv"
    spec = spec_for(opened, fresh, open_paths=(str(rig.tmp / "gone" / "x.h5"), str(other)))
    run(rig, zoo, spec)
    assert fresh.exists()


def test_free_space_refusal_and_rechecks(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    usage = shutil.disk_usage(rig.tmp)
    free = [usage.free]
    calls: list[int] = []

    def disk_usage(path: str) -> Any:
        calls.append(1)
        return usage._replace(free=free[0])

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    out = rig.tmp / "d.npy"
    spec = spec_for(opened, out, fmt="npy", runs=((0, 5),), spans=((0, 5),))
    free[0] = 1024**3 + 1000  # the margin fits, the 7 MB array does not
    with pytest.raises(TinyH5Error) as caught:
        run(rig, table, spec)
    assert caught.value.user_message.startswith("The export needs about ")
    assert caught.value.user_message.endswith(" and the disk has 1.0 GB free.")
    assert caught.value.hint == "Choose another folder or export fewer rows."
    assert not os.path.exists(spec.part_path)
    csv_spec = spec_for(opened, rig.tmp / "d.csv")
    with pytest.raises(TinyH5Error, match="The export needs about"):  # after the first band
        run(rig, table, csv_spec)
    assert not os.path.exists(csv_spec.part_path)
    free[0] = usage.free
    monkeypatch.setattr(ej, "EXPORT_SPACE_CHECK_BYTES", 256 * KiB)
    calls.clear()
    state, done = run(rig, table, csv_spec)
    # the first write after each further 256 KiB is checked: here nearly every format step's
    # block (about 0.9 MB; the first band's 256 rows are smaller)
    assert len(calls) >= state.format_steps - 3
    assert len(calls) >= done.nbytes // (2 * MiB)
    calls.clear()
    seen: list[int] = []

    def shrink(state: ExportState) -> None:
        seen.append(state.bytes_written)
        if state.bytes_written > 4 * MiB:
            free[0] = 1024**3

    with pytest.raises(TinyH5Error, match="The export needs about"):
        run(rig, table, csv_spec, on_step=shrink)
    assert not os.path.exists(csv_spec.part_path)


class _FullDisk(io.RawIOBase):
    """A part file whose writes fail with ENOSPC after ``limit`` bytes."""

    def __init__(self, path: str, limit: int) -> None:
        self._fh = open(path, "wb")  # noqa: SIM115  (closed by close())
        self._left = limit

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        n = len(memoryview(data).cast("B"))
        if n > self._left:
            raise OSError(errno.ENOSPC, "No space left on device")
        self._left -= n
        return self._fh.write(data)

    def flush(self) -> None:
        self._fh.flush()

    def fileno(self) -> int:
        return self._fh.fileno()

    def close(self) -> None:
        super().close()  # flushes through self.flush() first
        self._fh.close()


def test_enospc_and_abort_delete_the_part_file(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    out = rig.tmp / "full.csv"
    spec = spec_for(opened, out)
    monkeypatch.setattr(ej, "open", lambda path, _mode: _FullDisk(path, 1 * MiB), raising=False)
    with pytest.raises(TinyH5Error) as caught:
        run(rig, table, spec)
    assert caught.value.user_message == "Could not write 'full.csv': No space left on device."
    assert caught.value.hint == "Choose another folder."
    assert not os.path.exists(spec.part_path)
    assert not out.exists()
    monkeypatch.undo()
    handle = rig.handle(table)
    state = plan_export(rig.slicer, handle, spec, tiles=None)
    for _ in range(4):
        export_step(state, rig.slicer, handle, check=lambda: None)
    assert os.path.exists(spec.part_path)
    abort_export(state)
    abort_export(state)
    assert not os.path.exists(spec.part_path)
    assert not out.exists()
    assert rig.budget.used(READ_SCRATCH) == 0
    with pytest.raises(TinyH5Error, match="closed"):
        export_step(state, rig.slicer, handle, check=lambda: None)


def test_cancel_before_a_read_deletes_the_part_file(fixtures: FixtureStore, rig: Rig) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    spec = spec_for(opened, rig.tmp / "c.csv")
    calls = [0]

    def check() -> None:
        calls[0] += 1
        if calls[0] > 5:
            raise Cancelled

    with pytest.raises(Cancelled):
        run(rig, table, spec, check=check)
    assert not os.path.exists(spec.part_path)
    assert rig.budget.used(READ_SCRATCH) == 0


def test_check_runs_before_every_read(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/series_1e9")
    events: list[str] = []
    real = rig.slicer.read

    def read(handle: FileHandle, request: ReadRequest) -> ReadResult:
        events.append("read")
        return real(handle, request)

    monkeypatch.setattr(rig.slicer, "read", read)
    run(
        rig,
        sparse,
        spec_for(opened, rig.tmp / "k.csv", rows=(0, 3_000_000)),
        check=lambda: events.append("check"),
    )
    assert events.count("read") >= 2
    for i, event in enumerate(events):
        if event == "read":
            assert events[i - 1] == "check"


def test_the_sync_is_its_own_step_and_the_target_is_replaced_at_the_end(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    out = rig.tmp / "replace.csv"
    out.write_text("old contents\n")
    spec = spec_for(opened, out, rows=(0, 1000))
    syncs: list[int] = []
    replaces: list[tuple[str, str]] = []
    real_replace = os.replace
    monkeypatch.setattr(os, "fsync", syncs.append)

    def replace(src: str, dst: str) -> None:
        replaces.append((src, dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    handle = rig.handle(table)
    state = plan_export(rig.slicer, handle, spec, tiles=None)
    steps: list[tuple[str, int, int]] = []
    try:
        while True:
            before = state.bytes_written
            more = export_step(state, rig.slicer, handle, check=lambda: None)
            steps.append((state.last_step, len(syncs), state.bytes_written - before))
            assert out.read_text() == "old contents\n"
            if not more:
                break
        done = finish_export(state)
    finally:
        abort_export(state)
    assert steps[-1] == ("sync", 1, 0)
    assert steps[-2][0] == "flush"
    assert steps[-2][1] == 0
    assert all(n == 0 for _, n, _ in steps[:-1])
    assert replaces == [(spec.part_path, str(out))]
    assert out.stat().st_size == done.nbytes
    assert read_csv(out)[0][0] == "row"
    assert done.elapsed_ms > 0
    assert done.rows == 1000
    assert state.closed


def test_progress_is_throttled_and_reaches_the_total(fixtures: FixtureStore, rig: Rig) -> None:
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/series_1e9")
    spec = spec_for(opened, rig.tmp / "p.csv", rows=(0, 2_000_000))
    handle = rig.handle(sparse)
    state = plan_export(rig.slicer, handle, spec, tiles=None)
    reports = []
    try:
        assert export_progress(state, now=state.started + 0.1) is None
        clock = state.started
        while export_step(state, rig.slicer, handle, check=lambda: None):
            clock += 0.1
            report = export_progress(state, now=clock)
            if report is not None:
                reports.append(report)
        finish_export(state)
    finally:
        abort_export(state)
    assert reports
    assert all(r.rows_total == 2_000_000 for r in reports)
    done = [r.rows_done for r in reports]
    assert done == sorted(done)
    assert all(b - a >= 0 for a, b in itertools.pairwise(r.bytes_written for r in reports))
    assert state.rows_done == 2_000_000
    for report in reports:
        assert_plain(report)


def test_vds_with_missing_sources_warns(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    missing = rig.grid(zoo, "/vds/missing")
    _, done = run(rig, zoo, spec_for(missing, rig.tmp / "v.csv", rows=(0, 50), runs=((0, 5),)))
    assert done.warnings
    assert all("of this virtual dataset" in w and w.endswith("fill value.") for w in done.warnings)
    good = rig.grid(zoo, "/vds/good")
    _, done = run(rig, zoo, spec_for(good, rig.tmp / "v.csv", rows=(0, 50), runs=((0, 5),)))
    assert done.warnings == ()


def test_a_changed_shape_is_a_changed_file(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/dtypes/float64")
    stale = SliceSpec((11,), 0, None, (0,))
    with pytest.raises(FileChangedError):
        run(rig, zoo, spec_for(opened, rig.tmp / "c.csv", slice_spec=stale, rows=(0, 3)))


def test_job_export_cleanup(rig: Rig) -> None:
    part = rig.tmp / f"out.csv.{os.getpid()}-3.tinyh5-part"
    part.write_bytes(b"partial")
    assert job_export_cleanup(rig.ctx, token(), part_path=str(part)) is True
    assert not part.exists()
    assert job_export_cleanup(rig.ctx, token(), part_path=str(part)) is False
    with pytest.raises(ValueError, match="not an export part file"):
        job_export_cleanup(rig.ctx, token(), part_path=str(rig.tmp / "out.csv"))


def test_steps_are_bounded_and_the_budget_returns(fixtures: FixtureStore, rig: Rig) -> None:
    """big_table, every field: format steps of at most 2^16 cells, read steps of at most one
    8 MiB band (or one chunk), and read_scratch back where it started."""
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    start = rig.budget.used(READ_SCRATCH)
    peaks: list[int] = []
    state, done = run(
        rig,
        table,
        spec_for(opened, rig.tmp / "b.csv"),
        on_step=lambda _state: peaks.append(rig.budget.used(READ_SCRATCH)),
    )
    assert state.max_step_cells <= EXPORT_STEP_CELLS
    assert state.max_read_decode <= max(8 * MiB, state.chunk_bytes)
    assert state.format_steps >= 262_144 * 7 // EXPORT_STEP_CELLS
    assert max(peaks) < 64 * MiB
    assert rig.budget.used(READ_SCRATCH) == start
    assert done.rows == 262_144
    assert read_csv(rig.tmp / "b.csv")[-1][0] == "262143"


def test_band_rows_rule() -> None:
    """3.6 #3's band rows: whole chunk rows within cap (values and one chunk column's decode),
    one chunk row with a TileMap, rows within a chunk row when one chunk row is wider."""
    assert ej._band_rows(8, 524_288, 4 * MiB, 8 * MiB, one_chunk_row=False) == 1_048_576
    assert ej._band_rows(8 * 64, 4096, 128 * MiB, 128 * MiB, one_chunk_row=False) == 4096
    assert ej._band_rows(8, 1024, 8 * MiB, 8 * MiB, one_chunk_row=False) == 1024
    assert ej._band_rows(160_000, 196, 613_088, 8 * MiB, one_chunk_row=False) == 52
    assert ej._band_rows(8, 64, 64 * 8, 8 * MiB, one_chunk_row=True) == 64
    assert ej._band_rows(100, 0, 0, 8 * MiB, one_chunk_row=False) == 8 * MiB // 100
    for a, b, c, br in ((0, 1000, 196, 52), (17, 950, 196, 52), (0, 400, 196, 52), (5, 9, 4, 8)):
        bands, pos = [], a
        while pos < b:
            end = ej._band_end(pos, b, c, br)
            bands.append((pos, end))
            pos = end
        pairs = sum((e - 1) // c - s // c + 1 for s, e in bands)
        assert pairs == ej._band_decodes(a, b, c, br)
        assert all(s // c == (e - 1) // c for s, e in bands) or br % c == 0
        shapes = ej._span_band_shapes(a, b, c, br)
        assert sum(n for _, n in shapes) == len(bands)
        assert sum(m * n for m, n in shapes) == pairs


def test_column_groups_of_runs(rig: Rig) -> None:
    """Groups follow the runs: whole chunk columns, ≤ cap decoded, ≤ 2^16 columns, fill runs
    from the written map, and each group's logicals in run order."""
    path = rig.tmp / "g.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", shape=(64, 300_000), dtype="<f8", chunks=(64, 1000))
    opened = rig.grid(path, "/m")
    spec = spec_for(opened, rig.tmp / "g.csv", runs=((150_000, 100_000), (0, 120)), rows=(0, 64))
    handle = rig.handle(path)
    state = plan_export(rig.slicer, handle, spec, tiles=None)
    try:
        groups = ej._matrix_groups(state, m=1, written=None)
        assert all(g.kind == "read" for g in groups)
        assert all(g.j1 - g.j0 <= EXPORT_STEP_CELLS for g in groups)
        assert all(g.decode <= state.cap for g in groups)
        logicals = [i for g in groups for i in g.logicals]
        assert logicals == [*range(150_000, 250_000), *range(120)]
        assert [g.j0 for g in groups] == sorted(g.j0 for g in groups)
        written = np.array([150, 151, 249], dtype=np.int64)
        mixed = ej._matrix_groups(state, m=1, written=written)
        kinds = [(g.kind, g.j0, g.j1) for g in mixed]
        assert kinds == [
            ("read", 0, 2000),
            ("fill", 2000, 99_000),
            ("read", 99_000, 100_000),
            ("fill", 100_000, 100_120),
        ]
    finally:
        abort_export(state)


def test_constant_contiguous_matrix_exports_without_reading(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/contig_2d_400g`` (unallocated contiguous storage, fill -2.0): every cell is fill, no
    read."""
    contig = fixtures.path("huge_contig", "huge_contig.h5")
    opened = rig.grid(contig, "/contig_2d_400g")
    rig.spy(monkeypatch)
    out = rig.tmp / "c.csv"
    state, _ = run(
        rig, contig, spec_for(opened, out, rows=(999_990, 1_000_000), runs=((49_990, 10),))
    )
    assert rig.reads == []
    assert state.decode_bytes == 0
    got = read_csv(out)
    assert got[1] == ["999990", *(["-2.0"] * 10)]
    npy = rig.tmp / "c.npy"
    run(rig, contig, spec_for(opened, npy, fmt="npy", rows=(0, 3), runs=((0, 4),)))
    assert (np.load(npy) == -2.0).all()


def test_pace_false_copies_and_labels_never_sleep(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker formats without the I/O thread's pauses (rule 0.16 is the I/O thread's)."""
    sleeps: list[float] = []
    table = fixtures.path("big_table", "big_table.h5")
    opened = rig.grid(table, "/table")
    monkeypatch.setattr("time.sleep", sleeps.append)
    run(rig, table, spec_for(opened, rig.tmp / "n.csv", rows=(0, 20_000)))
    assert sleeps == []


def test_csv_of_compound_with_slider_and_scalar(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    for name, rows in (
        ("/shapes/compound_2d", (100, 300)),
        ("/shapes/scalar_compound", None),
        ("/shapes/scalar_f8", None),
    ):
        opened = rig.grid(zoo, name)
        ss = opened.spec
        if ss.sliders:
            ss = ss.with_index(ss.sliders[0], 2)
        spec = spec_for(opened, rig.tmp / "x.csv", rows=rows, slice_spec=ss)
        run(rig, zoo, spec)
        assert read_csv(rig.tmp / "x.csv") == copy_rows(rig, zoo, opened, spec), name


def test_sequence_helpers() -> None:
    assert ej._unique_names(["a.b", "a.b", "a.b~2", ""]) == ["a.b", "a.b~3", "a.b~2", "f3"]
    assert ej._merged_runs(((0, 5), (5, 3), (10, 0), (20, 2), (22, 1))) == ((0, 8), (20, 3))
    assert ej._rectangular([CellRange(0, 5, 0, 2), CellRange(0, 5, 2, 4)])
    assert ej._rectangular([CellRange(0, 2, 0, 4), CellRange(2, 5, 0, 4)])
    assert not ej._rectangular([CellRange(0, 5, 0, 2), CellRange(3, 8, 1, 4)])
    assert ej._split_slab((2, slice(0, 4), slice(0, 3)), (5, 4, 3)) == [
        (2, slice(0, 2), slice(0, 3)),
        (2, slice(2, 4), slice(0, 3)),
    ]
    assert ej._split_slab((slice(1, 2), slice(0, 3)), (5, 3)) == [
        (1, slice(0, 1)),
        (1, slice(1, 3)),
    ]
    assert ej._split_slab((1, 2), (5, 3)) is None


# ---------------------------------------------------------------------------------- edge cases
def test_compound_fill_path_reads_only_written_rows(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunked compound with unwritten chunks and a fill record: fill bands come from the
    fill's leaf texts (CSV) and bytes (NPY) without a read, equal to Copy and to h5py."""
    path = rig.tmp / "sparse_records.h5"
    dt = np.dtype([("id", "<i8"), ("pos", [("x", "<f4"), ("y", ">f8")]), ("tag", "S4")])
    fill = np.array((-1, (np.nan, -2.5), b"none"), dtype=dt)
    with h5py.File(path, "w") as f:
        d = f.create_dataset("r", shape=(100,), dtype=dt, chunks=(10,), fillvalue=fill)
        block = np.zeros(20, dtype=dt)
        block["id"] = np.arange(30, 50)
        block["pos"]["x"] = np.arange(20) * 0.5
        block["tag"] = b"ok"
        d[30:50] = block
    opened = rig.grid(path, "/r")
    rig.spy(monkeypatch)
    out = rig.tmp / "r.csv"
    spec = spec_for(opened, out, rows=(5, 95))
    run(rig, path, spec)
    assert read_csv(out) == copy_rows(rig, path, opened, spec)
    assert [r.selection for r in rig.reads] == [(slice(30, 40),), (slice(40, 50),)] or all(
        isinstance(r.selection, tuple)
        and isinstance(r.selection[0], slice)
        and 30 <= r.selection[0].start < r.selection[0].stop <= 50
        for r in rig.reads
    )
    assert read_csv(out)[1][1:] == ["-1", "nan", "-2.5", "none"]
    npy = rig.tmp / "r.npy"
    run(rig, path, spec_for(opened, npy, fmt="npy", rows=(5, 95)))
    loaded = np.load(npy)
    raw = h5_values(path, "/r")[5:95]
    np.testing.assert_array_equal(loaded["id"], raw["id"])
    np.testing.assert_array_equal(loaded["pos.x"], raw["pos"]["x"])
    np.testing.assert_array_equal(loaded["pos.y"], raw["pos"]["y"])
    assert loaded.dtype["pos.y"].isnative
    np.testing.assert_array_equal(loaded["tag"], raw["tag"])


def test_listed_fill_bands_span_many_chunk_rows(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/grid_1e10x1e6`` rows 0..5,000 of columns 0..10 with a TileMap: chunk row 0 is read,
    chunk rows 1-4 hold no written tile in those columns and form one fill band."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = rig.grid(sparse, "/grid_1e10x1e6")
    tiles = FakeTiles(sparse, "/grid_1e10x1e6", np.int64(-1))
    rig.spy(monkeypatch)
    out = rig.tmp / "g.csv"
    spec = spec_for(opened, out, rows=(0, 5000), runs=((0, 10),))
    state, _ = run(rig, sparse, spec, tiles=tiles)
    assert len(rig.reads) == 1
    assert state.read_steps == 1
    assert read_csv(out) == copy_rows(rig, sparse, opened, spec)


def test_matrix_selection_with_ranges_equals_copy(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/layouts/chunked_all_builtin")
    ranges = (CellRange(2, 9, 0, 3), CellRange(6, 15, 5, 8), CellRange(20, 22, 1, 2))
    spec = spec_for(
        opened,
        rig.tmp / "ms.csv",
        runs=((10, 3), (40, 3)),
        spans=((0, 3), (5, 8)),
        ranges=ranges,
        row_spans=((2, 15), (20, 22)),
        scope="selection",
    )
    run(rig, zoo, spec)
    got = read_csv(rig.tmp / "ms.csv")
    assert got == copy_rows(rig, zoo, opened, spec)
    assert got[0][1:] == ["10", "11", "12", "40", "41", "42"]


def test_a_null_dataspace_exports_nothing_but_its_header(fixtures: FixtureStore, rig: Rig) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/shapes/null_f4")
    out = rig.tmp / "null.csv"
    state, done = run(rig, zoo, spec_for(opened, out))
    assert read_csv(out) == [["row", "null_f4"]]
    assert done.rows == 0
    assert state.read_steps == 0
    npy = rig.tmp / "null.npy"
    run(rig, zoo, spec_for(opened, npy, fmt="npy"))
    assert np.load(npy).shape == (0,)


def test_a_refused_band_array_halves_the_band_and_a_retried_step_resumes(
    fixtures: FixtureStore, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NPY: a refused band reservation re-plans the band at half its rows (no group skipped);
    a single row's refusal raises and the same step, retried after room was made (the worker's
    rule), continues where it stopped."""
    zoo = fixtures.path("zoo", "zoo.h5")
    opened = rig.grid(zoo, "/layouts/chunked_all_builtin")
    data = h5_values(zoo, "/layouts/chunked_all_builtin")
    out = rig.tmp / "half.npy"
    spec = spec_for(opened, out, fmt="npy", runs=((100, 100), (0, 50)))
    real = ej._reserve
    refusals = [True]
    above = [64 * 150 * 4]

    def reserve(state: ExportState, nbytes: int, what: str) -> Any:
        if refusals and nbytes > above[0]:
            refusals.pop()
            raise BudgetExceededError(nbytes, 0, account=READ_SCRATCH)
        return real(state, nbytes, what)

    monkeypatch.setattr(ej, "_reserve", reserve)
    state, _ = run(rig, zoo, spec)
    assert state.band_limit is not None
    expected = data[:, [*range(100, 200), *range(50)]]
    np.testing.assert_array_equal(np.load(out), expected)
    # a single row refused once: the step raises, the retry continues
    handle = rig.handle(zoo)
    one = spec_for(opened, out, fmt="npy", rows=(7, 8), runs=((0, 300),))
    state = plan_export(rig.slicer, handle, one, tiles=None)
    try:
        refusals.append(True)
        above[0] = 0
        with pytest.raises(BudgetExceededError):
            drain(rig, handle, state)
        drain(rig, handle, state)
        finish_export(state)
    finally:
        abort_export(state)
    np.testing.assert_array_equal(np.load(out), data[7:8])


def drain(rig: Rig, handle: FileHandle, state: ExportState) -> None:
    while export_step(state, rig.slicer, handle, check=lambda: None):
        pass


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete an open file")
def test_a_deleted_file_fails_the_export_and_removes_the_part(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = rig.tmp / "gone.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(200_000, dtype="<f8"), chunks=(1000,))
    opened = rig.grid(path, "/v")
    spec = spec_for(opened, rig.tmp / "gone.csv")
    monkeypatch.setattr(ej, "EXPORT_BAND_BYTES", 64 * KiB)  # 8,192-row bands: many reads
    handle = rig.handle(path)
    state = plan_export(rig.slicer, handle, spec, tiles=None)
    try:
        assert export_step(state, rig.slicer, handle, check=lambda: None)
        path.unlink()
        with pytest.raises(TinyH5Error) as caught:
            drain(rig, handle, state)
        assert type(caught.value).__name__ == "FileGoneError"
    finally:
        abort_export(state)
    assert not os.path.exists(spec.part_path)
    assert not (rig.tmp / "gone.csv").exists()


def test_a_time_scale_header_goes_out_in_small_steps(rig: Rig) -> None:
    """A CF-time column scale: each header text formatted alone (Copy with Headers' texts),
    at most EXPORT_HEADER_STEP_COLUMNS columns per header step."""
    path = rig.tmp / "times.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("m", data=np.ones((2, 3000), dtype="<i2"))
        cols = f.create_dataset("t", data=np.linspace(0.0, 2.0, 3000) ** 3)
        cols.attrs.create("units", np.bytes_(b"days since 1990-01-01"))
        cols.make_scale("t")
        f["m"].dims[1].attach_scale(cols)
    opened = rig.grid(path, "/m")
    out = rig.tmp / "times.csv"
    spec = spec_for(opened, out)
    steps: list[str] = []
    state, _ = run(rig, path, spec, on_step=lambda st: steps.append(st.last_step))
    assert state.last_step == "sync"
    assert steps.count("header") == 3  # 3,000 columns: 1,024 + 1,024 + 952
    got = read_csv(out)
    assert got == copy_rows(rig, path, opened, spec)
    assert got[0][1] == "1990-01-01"
    assert all(len(line) == 3001 for line in got)

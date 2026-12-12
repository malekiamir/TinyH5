"""Tests of the column scanner ``tinyh5.services.plot_scan`` (M4 contract 8.1.2, section 9 W2-0A).

Scans, range M4 and the coarse preview run on the ci fixtures and tmp files and are compared
with the brute-force references of ``tests/core/oracles.py`` and with values read directly
through h5py. A spy wraps the Slicer's block reads and requests, so the tests can see which
chunks a step decodes, which fields it names, and that ``check()`` runs before every read.
"""

from __future__ import annotations

import gc
import math
import time
import tracemalloc
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tinyh5.core import decimate as d
from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.cost import required_raise
from tinyh5.core.errors import BudgetExceededError, SelectionError, TinyH5Error
from tinyh5.core.filehandle import FileHandle, open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer, StorageLayout
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes as pa
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import ColumnSpec, column_specs, convention_names
from tinyh5.services.plot_types import (
    CoarseRequest,
    ColumnRef,
    DensitySpec,
    HistSpec,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    ViewRequest,
)

type Array = NDArray[Any]

VIEW: Final = ("plot", 0)
#: ``/series_1e9`` (M4_WAVE_1-0 section 1; manifest ``formula``), restated here.
SAW_PERIOD: Final = 65_536
SAW_OFFSET: Final = 32_768
SPIKES: Final = ((1_000_003, 7, 1e6), (999_983, 11, -1e6))
SLICE_BYTES: Final = ps.SCAN_COMPUTE_SLICE * 8
#: Statistics of up to this many values are checked against the exact reference.
EXACT_STATS_MAX: Final = 1 << 18


def series_values(r0: int, r1: int) -> NDArray[np.float64]:
    rows = np.arange(r0, r1, dtype=np.int64)
    values = (rows % SAW_PERIOD).astype(np.float64) - float(SAW_OFFSET)
    for modulus, remainder, value in SPIKES:
        values[rows % modulus == remainder] = value
    return values


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


def specs_of(handle: FileHandle, slicer: Slicer, path: str) -> tuple[ColumnSpec, ...]:
    """The column specs of a dataset as the grid builds them (its conventions read)."""
    info = slicer.info(handle, path)
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    values = {a.name: a.value for a in attrs if a.name in wanted and not a.truncated}
    return column_specs(info, values, {})


def direct(path: Path | str, name: str, selection: Any = ()) -> Array:
    """Values read with h5py, past the read-path guard (references only)."""
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        out: Array = np.asarray(f[name][selection])
        return out


def table_fields(path: Path | str, *names: str) -> dict[str, Array]:
    """Numeric fields of big_table ``/table`` (its text fields are never read)."""
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        data = f["/table"].fields(list(names))[:]
    return {name: np.ascontiguousarray(data[name]) for name in names}


def scan_spec(
    path: str, refs: Sequence[ColumnRef], n: int, *, roles: Sequence[str] | None = None, **kw: Any
) -> ScanSpec:
    fields: dict[str, Any] = {
        "view": VIEW,
        "gen": 1,
        "scan_id": 7,
        "path": path,
        "refs": tuple(refs),
        "roles": tuple(roles) if roles is not None else tuple("y" for _ in refs),
        "n": n,
        "pyramid": True,
        "emit_from": 1,
        "ui_from": 1,
        "file_levels": (),
        "cache_dir": None,
        "cache_cap": 0,
        "cache_min_free": 0,
        "cache_final": None,
        "cache_key": None,
        "min_cache_s": 0.0,
        "hist": None,
        "density": None,
        "known_stats": (),
        "partial_ms": 0.0,
        "hist_ms": 0.0,
        "density_ms": 0.0,
    }
    fields.update(kw)
    return ScanSpec(**fields)


def selected(request: ReadRequest, dim: int) -> slice:
    """The slice a request selects on dimension ``dim``."""
    selection = request.selection
    assert isinstance(selection, tuple)
    item = selection[dim]
    assert isinstance(item, slice)
    return item


def no_check() -> None:
    return None


@dataclass
class Run:
    result: ScanResult
    partials: list[ScanPartial]
    steps: int


def run_scan(
    slicer: Slicer,
    handle: FileHandle,
    spec: ScanSpec,
    columns: Sequence[ColumnSpec],
    *,
    sink: ps.LevelSink | None = None,
    check: Callable[[], None] = no_check,
    before_step: Callable[[], None] | None = None,
) -> Run:
    state = ps.plan_scan(slicer, handle, spec, columns=columns, sink=sink)
    partials: list[ScanPartial] = []
    steps = 0
    try:
        while True:
            if before_step is not None:
                before_step()
            more = ps.scan_step(state, slicer, handle, check=check)
            steps += 1
            p = ps.scan_partial(state, now=time.monotonic())
            if p is not None:
                partials.append(p)
            if not more:
                break
        assert not ps.scan_step(state, slicer, handle, check=check)
        result = ps.scan_result(state)
    finally:
        ps.close_scan(state)
    return Run(result, partials, steps)


def assemble(run: Run, ref: int, n: int, dtype: np.dtype[Any]) -> dict[int, d.PyramidLevel]:
    """The UI levels of one column rebuilt from every partial's deltas and the result's
    (``LevelBuffer.append`` refuses gaps and repeats), each complete."""
    buffers: dict[int, d.LevelBuffer] = {}
    for deltas in [p.deltas[ref] for p in run.partials] + [run.result.deltas[ref]]:
        for delta in deltas:
            buf = buffers.setdefault(delta.level, d.LevelBuffer(delta.level, n, dtype))
            buf.append(delta)
    for level, buf in buffers.items():
        assert buf.filled == d.level_count(n, level), level
    return {level: buf.view() for level, buf in buffers.items()}


def records(level: d.PyramidLevel) -> d.BucketRecords:
    return level.records(level.j0, level.j0 + level.count)


def check_stats(cs: st.ColumnStats, values: Array, *, nat: bool = False) -> None:
    """Counts and extremes exact; mean and std within 1e-12 relative of the exact reference,
    or for cancelling data within ``8 eps log2(n) mean|x - pivot|`` (contract 8.1.1)."""
    want = orc.brute_counts(values, nat=nat)
    assert (cs.n_finite, cs.n_nan, cs.n_posinf, cs.n_neginf) == (
        want["n_finite"],
        want["n_nan"],
        want["n_posinf"],
        want["n_neginf"],
    )
    assert (cs.min, cs.max) == (want["min"], want["max"])
    finite = np.asarray(values)[~orc.nonfinite(values, nat=nat)]
    if finite.shape[0] <= EXACT_STATS_MAX:
        ref = orc.exact_mean_std(values, nat=nat)
    else:  # NumPy's pairwise sums on well-conditioned data (the exact reference costs 100 B/value)
        wide = finite.astype(np.float64)
        ref = (float(np.mean(wide)), float(np.std(wide)))
    if ref is None:
        assert cs.mean is None
        assert cs.std is None
        return
    assert cs.mean is not None
    assert cs.std is not None
    finite = finite.astype(np.float64)
    spread = float(np.mean(np.abs(finite - finite[0])))
    cancel = 8 * np.finfo(np.float64).eps * math.log2(max(2, finite.shape[0])) * spread
    assert math.isclose(cs.mean, ref[0], rel_tol=1e-12, abs_tol=max(cancel, 1e-300))
    assert math.isclose(cs.std, ref[1], rel_tol=1e-12, abs_tol=max(cancel, 1e-300))


def as_records(br: orc.BruteRecords) -> d.BucketRecords:
    return d.BucketRecords(*(np.asarray(getattr(br, name)) for name in orc.M4_FIELDS))


# ------------------------------------------------------------------------------ the spy
@dataclass(frozen=True)
class BlockRead:
    path: str
    chunk: object
    start: tuple[int, ...]
    stop: tuple[int, ...]
    source: str
    step: int


class Spy:
    """Wraps a Slicer's block reads (streamed and direct) and its requests, and gives scans a
    ``check()`` that logs; ``events`` interleaves ``"check"`` and ``"read"`` in call order."""

    def __init__(self, slicer: Slicer, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reads: list[BlockRead] = []
        self.requests: list[ReadRequest] = []
        self.events: list[str] = []
        self.step = 0
        block_values = slicer._block_values
        direct_block = slicer._direct_block
        iter_blocks = slicer.iter_blocks
        read = slicer.read

        def spy_block_values(ctx: Any, block: Any) -> Any:
            values, source = block_values(ctx, block)
            self._log(ctx, block, source)
            return values, source

        def spy_direct_block(ctx: Any, block: Any, dest: Any, src: Any, out: Any) -> Any:
            source = direct_block(ctx, block, dest, src, out)
            self._log(ctx, block, source)
            return source

        def spy_iter_blocks(handle: FileHandle, request: ReadRequest) -> Any:
            self.requests.append(request)
            return iter_blocks(handle, request)

        def spy_read(handle: FileHandle, request: ReadRequest) -> Any:
            self.requests.append(request)
            return read(handle, request)

        monkeypatch.setattr(slicer, "_block_values", spy_block_values)
        monkeypatch.setattr(slicer, "_direct_block", spy_direct_block)
        monkeypatch.setattr(slicer, "iter_blocks", spy_iter_blocks)
        monkeypatch.setattr(slicer, "read", spy_read)

    def _log(self, ctx: Any, block: Any, source: str) -> None:
        self.reads.append(
            BlockRead(
                ctx.recipe.path,
                block.chunk,
                tuple(block.start),
                tuple(block.stop),
                source,
                self.step,
            )
        )
        if source == "read":
            self.events.append("read")

    def check(self) -> None:
        self.events.append("check")

    def next_step(self) -> None:
        self.step += 1

    def decoded(self) -> list[BlockRead]:
        return [r for r in self.reads if r.source == "read"]

    def assert_checked_before_every_read(self) -> None:
        armed = False
        for event in self.events:
            if event == "check":
                armed = True
            else:
                assert armed, "a block was read without check() before it"
                armed = False


class MemorySink:
    """An in-memory ``LevelSink``: keeps the deltas (or only counts them)."""

    def __init__(self, *, keep: bool = True, fail_after: int | None = None) -> None:
        self.deltas: list[d.PyramidLevel] = []
        self.records = 0
        self.touches = 0
        self.keep = keep
        self.fail_after = fail_after
        self.on_write: Callable[[d.PyramidLevel], None] | None = None

    def write(self, delta: d.PyramidLevel) -> None:
        if self.fail_after is not None and self.records >= self.fail_after:
            raise OSError(28, "No space left on device")
        self.records += delta.count
        if self.on_write is not None:
            self.on_write(delta)
        if self.keep:
            self.deltas.append(delta)

    def touch(self) -> None:
        self.touches += 1


def sink_levels(sink: MemorySink, n: int, dtype: np.dtype[Any]) -> dict[int, d.PyramidLevel]:
    buffers: dict[int, d.LevelBuffer] = {}
    for delta in sink.deltas:
        buf = buffers.setdefault(delta.level, d.LevelBuffer(delta.level, n, dtype))
        buf.append(delta)
    return {level: buf.view() for level, buf in buffers.items()}


# ------------------------------------------------------------------------------ small units
def test_spread_order_is_the_bit_reversed_sequence() -> None:
    assert ps.spread_order(8) == [0, 7, 4, 2, 6, 1, 5, 3]
    assert ps.spread_order(0) == []
    assert ps.spread_order(1) == [0]
    assert ps.spread_order(2) == [0, 1]
    assert ps.spread_order(3) == [0, 2, 1]
    assert ps.spread_order(5)[:3] == [0, 4, 2]
    for n in [*range(1, 130), 1_000, 4_097, 65_536]:
        order = ps.spread_order(n)
        assert sorted(order) == list(range(n)), n
        assert order[: min(n, 2)] == [0, n - 1][: min(n, 2)]


def test_segment_rows_follow_the_storage() -> None:
    chunked = d_fill("chunked", chunk_rows=4096, chunk_bytes=32_768)
    assert ps.segment_rows(chunked, 8) == 4096
    contiguous = d_fill("contiguous")
    assert ps.segment_rows(contiguous, 8) == ps.SCAN_STEP_BYTES // 8 == 1_048_576
    assert ps.segment_rows(None, 24) == ps.SCAN_STEP_BYTES // 24
    assert ps.segment_rows(None, 10 * MiB) == 1


def d_fill(layout: StorageLayout, *, chunk_rows: int = 0, chunk_bytes: int = 0) -> FillRuns:
    return FillRuns(
        100_000, np.array([[0, 100_000]], np.int64), np.float64(0.0), layout, chunk_rows,
        chunk_bytes, 8, False,
    )  # fmt: skip


def test_decode_estimate_is_chunk_and_row_arithmetic(
    fixtures: FixtureStore, slicer: Slicer, tmp_path: Path
) -> None:
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c, cb = record["shape"][0], record["chunks"][0], record["chunk_bytes"]
    written = set(record["written_chunks"])
    with open_file(sparse, slicer.budget) as handle:
        info = slicer.info(handle, "/series_1e9")
        fill = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
        assert fill is not None
        assert ps.decode_estimate(info, fill, 0, n) == len(written) * cb == 64 * MiB
        for r0, r1 in [(0, 1), (c - 1, c + 1), (3 * c, 300 * c), (4 * c, 270 * c), (0, 0)]:
            chunks = {k for k in range(r0 // c, -(-r1 // c)) if k in written} if r1 > r0 else set()
            assert ps.decode_estimate(info, fill, r0, r1) == len(chunks) * cb, (r0, r1)
    table = fixtures.path("big_table", "big_table.h5")
    with open_file(table, slicer.budget) as handle:
        info = slicer.info(handle, "/table")
        fill = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
        assert fill is not None
        assert not fill.listed
        assert info.chunk_bytes is not None
        assert ps.decode_estimate(info, fill, 1, 65_537) == 2 * info.chunk_bytes
        assert ps.segment_rows(fill, fill.row_bytes) == 65_536
    path = tmp_path / "contig.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(1000, dtype=np.float64))
    with open_file(path, slicer.budget) as handle:
        info = slicer.info(handle, "/v")
        fill = slicer.fill_runs(handle, "/v", axis=0, index=(0,))
        assert fill is not None
        assert fill.layout == "contiguous"
        assert ps.decode_estimate(info, fill, 10, 110) == 800
        assert ps.decode_estimate(info, None, 10, 110) == 800  # no FillRuns: rows x element
    zoo = fixtures.path("zoo", "zoo.h5")
    with open_file(zoo, slicer.budget) as handle:
        info = slicer.info(handle, "/vds/good")
        assert slicer.fill_runs(handle, "/vds/good", axis=0, index=(0, 3)) is None
        assert ps.decode_estimate(info, None, 0, 400) == 400 * 4
    contig = fixtures.path("huge_contig", "huge_contig.h5")
    with open_file(contig, slicer.budget) as handle:
        info = slicer.info(handle, "/contig_200g")
        fill = slicer.fill_runs(handle, "/contig_200g", axis=0, index=(0,))
        assert fill is not None
        assert fill.constant
        assert ps.decode_estimate(info, fill, 0, fill.n) == 0


# ------------------------------------------------------------------------------ scans on fixtures
def test_big_table_fields_share_one_pass(
    fixtures: FixtureStore, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``value``, ``id`` and ``ts`` of big_table in one pass: one request per window naming
    only those fields (never ``note`` or ``code``), each chunk decoded once, and levels,
    statistics and sortedness equal to the oracles [SC9]."""
    path = fixtures.path("big_table", "big_table.h5")
    names = ("value", "id", "ts")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        n = slicer.info(handle, "/table").shape[0]  # type: ignore[index]
        refs = [ColumnRef("/table", member=(m,)) for m in names]
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/table", refs, n, roles=("y", "y", "x"))
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
    assert {r.fields for r in spy.requests} == {names}
    assert all(not ({"note", "code"} & set(r.fields or ())) for r in spy.requests)
    assert all(not r.use_cache for r in spy.requests)
    chunks = [r.chunk for r in spy.decoded()]
    assert sorted(chunks, key=repr) == sorted(set(chunks), key=repr)  # each chunk once
    assert len(chunks) == n // 65_536
    assert all(r.source == "read" for r in spy.reads)
    spy.assert_checked_before_every_read()
    data = table_fields(path, *names)
    for i, name in enumerate(names):
        values = orc.agg_values(data[name])
        dtype = values.dtype
        levels = assemble(run, i, n, dtype)
        assert sorted(levels) == list(range(1, d.top_level(n) + 1))
        for level, got in levels.items():
            assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == [], (
                name,
                level,
            )
        check_stats(run.result.stats[i], values)
        assert run.result.stats[i].exact
    ts = orc.agg_values(data["ts"])
    want = orc.brute_sortedness(ts)
    assert run.result.monotonic == want.sorted == "increasing"
    assert run.result.first_break_row is None
    assert run.partials
    assert all(p.monotonic == "increasing" for p in run.partials)
    assert all(p.scan_id == 7 and p.rows_total == n for p in run.partials)


def test_two_d_columns_of_one_chunk_column_are_one_box(
    fixtures: FixtureStore, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Columns 0 and 5 of ``/sparse`` share a chunk column and are read as one bounding box;
    column 65,686 is read on its own [SC10]; only written chunks are decoded, each once, and
    the fill rows make no read (``fill_blocks == 0``)."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    columns = (0, 5, 65_686)
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/sparse")
        n = 1_049_076
        refs = [ColumnRef("/sparse", axis=0, index=(0, c)) for c in columns]
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/sparse", refs, n, emit_from=1, ui_from=2)
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
    boxes = {r.selection[1] for r in spy.requests if isinstance(r.selection, tuple)}
    assert boxes == {slice(0, 6), 65_686}
    decoded = spy.decoded()
    assert all(r.source == "read" for r in spy.reads)  # no fill block was ever read
    chunks = [(r.chunk, r.path) for r in decoded]
    assert len(chunks) == len(set(chunks)) == 3  # rows 0 and 1024 of chunk column 0; (512, 64)
    spy.assert_checked_before_every_read()
    for i, c in enumerate(columns):
        values = direct(path, "/sparse", (slice(None), c))
        levels = assemble(run, i, n, np.dtype(np.float64))
        for level, got in levels.items():
            assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
        check_stats(run.result.stats[i], values)


def test_series_1e9_scan_reads_only_written_chunks(
    fixtures: FixtureStore, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fill runs of ``/series_1e9`` are fed by arithmetic: only its 16 written chunks are
    decoded, each once; level 3 equals the closed form (half-chunk buckets) [TS24]."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c = record["shape"][0], record["chunks"][0]
    written = list(record["written_chunks"])
    fill_bits = direct(path, "/series_1e9", 4 * c)
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/series_1e9")
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/series_1e9", [ColumnRef("/series_1e9")], n, emit_from=3, ui_from=3)
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
    assert all(r.source == "read" for r in spy.reads)
    starts = sorted(r.start[0] // c for r in spy.decoded())
    assert starts == sorted(written)
    spy.assert_checked_before_every_read()
    levels = assemble(run, 0, n, np.dtype(np.float64))
    assert sorted(levels) == [3, 4]
    b3 = d.level_bucket(3)
    parts = []
    for j in range(d.level_count(n, 3)):
        a, b = j * b3, min((j + 1) * b3, n)
        if a // c in written:
            parts.append(orc.brute_m4(series_values(a, b), a, [a, b]))
        else:
            nan = np.array([fill_bits], dtype=np.float64)
            parts.append(
                orc.BruteRecords(
                    np.array([a]), np.array([b]), nan, nan, nan, nan,
                    np.array([-1]), np.array([-1]), np.array([b - a]),
                )
            )  # fmt: skip
    want = orc.BruteRecords(
        *(np.concatenate([getattr(p, name) for p in parts]) for name in orc.M4_FIELDS)
    )
    assert orc.compare_records(records(levels[3]), want) == []
    cs = run.result.stats[0]
    assert cs.n_finite == sum(min((k + 1) * c, n) - k * c for k in written)
    assert cs.n_nan == n - cs.n_finite
    assert (cs.min, cs.max) == (-1e6, 1e6)


def full_range_reference(
    n: int, c: int, written: Sequence[int], edges: NDArray[np.int64], fill_bits: Any
) -> orc.BruteRecords:
    """M4 of ``/series_1e9`` over ``edges`` from its closed form: buckets without a written row
    are fill records; the others brute force over their rows (fill NaN between)."""
    written_set = set(written)
    parts = []
    for a, b in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
        if b <= a:
            continue
        chunks = [k for k in range(a // c, -(-b // c)) if k in written_set]
        if not chunks:
            nan = np.array([fill_bits], dtype=np.float64)
            parts.append(
                orc.BruteRecords(
                    np.array([a]), np.array([b]), nan, nan, nan, nan,
                    np.array([-1]), np.array([-1]), np.array([b - a]),
                )
            )  # fmt: skip
            continue
        values = np.full(b - a, np.float64(fill_bits))
        for k in chunks:
            lo, hi = max(a, k * c), min(b, (k + 1) * c, n)
            values[lo - a : hi - a] = series_values(lo, hi)
        parts.append(orc.brute_m4(values, a, [a, b]))
    return orc.BruteRecords(
        *(np.concatenate([getattr(p, name) for p in parts]) for name in orc.M4_FIELDS)
    )


@pytest.mark.parametrize("columns", [1200, 2560])
def test_series_1e9_full_range_m4_equals_its_closed_form(
    fixtures: FixtureStore,
    slicer: Slicer,
    monkeypatch: pytest.MonkeyPatch,
    columns: int,
) -> None:
    """The exact M4 of ``/series_1e9``'s full range on 1,200 and 2,560 device columns equals
    the closed form computed from the manifest's written chunks and formula [TS24]; only the
    written chunks are decoded."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c = record["shape"][0], record["chunks"][0]
    written = list(record["written_chunks"])
    fill_bits = direct(path, "/series_1e9", 4 * c)
    grid = d.PixelGrid(0.0, float(columns))
    ref = ColumnRef("/series_1e9")
    spec = RangeSpec(VIEW, 1, 3, "/series_1e9", (ref,), None, 0.0, float(n), 0, n, grid)
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/series_1e9")
        axis = pa.axis_for(cols[0], d.Selector.VALUE)
        spy = Spy(slicer, monkeypatch)
        state = ps.plan_range(slicer, handle, spec, columns=cols, axes=[axis])
        while ps.range_step(state, slicer, handle, check=spy.check):
            pass
        got = state.accs[0].result()
        points = ps.range_points(state)
        ps.close_range(state)
    edges = orc.brute_pixel_edges(0.0, float(n), 0.0, float(columns), n)
    assert np.array_equal(state.edges, edges)
    want = full_range_reference(n, c, written, edges, fill_bits)
    assert orc.compare_records(got, want) == []
    with_data = sum(
        any(k in set(written) for k in range(a // c, -(-b // c)))
        for a, b in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True)
    )
    assert int(np.count_nonzero(want.imin >= 0)) == with_data > 0
    expected = d.line_points(as_records(want))
    assert np.array_equal(points[0].x, expected.x)
    assert np.array_equal(points[0].y, expected.y, equal_nan=True)
    assert np.array_equal(points[0].rows, expected.rows)
    assert bool(points[0].x_exact.all())
    assert sorted({r.start[0] // c for r in spy.decoded()}) == sorted(written)
    spy.assert_checked_before_every_read()


# ------------------------------------------------------------------------------ windows and steps
def test_contiguous_column_is_read_in_8_mib_windows(
    tmp_path: Path, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An allocated contiguous column of 4 Mi float64 (32 MiB): at least 4 read steps, no read
    above 8 MiB, ``check()`` before each, a partial after each step with ``partial_ms=0``; its
    coarse plan has 32 spans of 1 MiB in spread order [CR4]."""
    n = 4 * 1024 * 1024
    rng = np.random.default_rng(4)
    values = rng.standard_normal(n).cumsum()
    values[rng.random(n) < 0.001] = np.nan
    path = tmp_path / "contig.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=values)
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/v")
        fill = slicer.fill_runs(handle, "/v", axis=0, index=(0,))
        assert fill is not None
        assert fill.layout == "contiguous"
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/v", [ColumnRef("/v")], n)
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
        read_steps = {r.step for r in spy.decoded()}
        assert len(read_steps) >= 4
        for r in spy.decoded():
            assert (r.stop[0] - r.start[0]) * 8 <= ps.SCAN_STEP_BYTES
        for read in spy.requests:
            rows = selected(read, 0)
            assert (rows.stop - rows.start) * 8 <= ps.SCAN_STEP_BYTES
        spy.assert_checked_before_every_read()
        assert len(run.partials) >= 2
        assert run.partials[0].rows_done < run.partials[-1].rows_done <= n
        levels = assemble(run, 0, n, np.dtype(np.float64))
        for level, got in levels.items():
            assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
        check_stats(run.result.stats[0], values)

        request = CoarseRequest(VIEW, 1, 1, (ColumnRef("/v"),), n, 400.0)
        state = ps.plan_coarse(slicer, handle, request, columns=[cols], fills=[fill])
        assert state.spans_total == 32
        spans = []
        while (span := ps.coarse_step(state, slicer, handle)) is not None:
            spans.append(span)
        ps.close_coarse(state)
    span_rows = ps.COARSE_CONTIG_SPAN_BYTES // 8
    assert [s.r0 // span_rows for s in spans] == ps.spread_order(32)
    assert all(s.r1 - s.r0 == span_rows and not s.constant for s in spans)
    assert (state.spans_read, state.rows_read, state.skipped) == (32, n, 0)
    for s in spans:
        edges = d.even_edges(s.r0, s.r1, ps.COARSE_SPAN_BUCKETS)
        want = orc.brute_m4(values[s.r0 : s.r1], s.r0, edges)
        assert orc.compare_records(s.records[0], want) == []


@pytest.mark.parametrize(
    ("chunk_rows", "rows"), [(32_768, 2 * 1024 * 1024), (2 * 1024 * 1024, 4 * 1024 * 1024)]
)
def test_a_step_decodes_one_window_or_one_chunk(
    tmp_path: Path,
    slicer: Slicer,
    monkeypatch: pytest.MonkeyPatch,
    chunk_rows: int,
    rows: int,
) -> None:
    """A read step decodes at most ``SCAN_STEP_BYTES`` (32 chunks of 256 KiB), or one chunk
    when a chunk is larger (16 MiB); every chunk is decoded once."""
    values = series_values(0, rows)
    path = tmp_path / "chunks.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=values, chunks=(chunk_rows,), compression="gzip")
    chunk_bytes = chunk_rows * 8
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/v")
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/v", [ColumnRef("/v")], rows, ui_from=2)
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
    per_step: dict[int, set[object]] = {}
    for r in spy.decoded():
        per_step.setdefault(r.step, set()).add(r.chunk)
    for chunks in per_step.values():
        decoded = len(chunks) * chunk_bytes
        assert decoded <= ps.SCAN_STEP_BYTES or len(chunks) == 1
    assert sum(len(c) for c in per_step.values()) == rows // chunk_rows
    if chunk_bytes < ps.SCAN_STEP_BYTES:
        assert max(len(c) for c in per_step.values()) == ps.SCAN_STEP_BYTES // chunk_bytes
    spy.assert_checked_before_every_read()
    check_stats(run.result.stats[0], values)


def test_a_long_fill_run_is_split_and_reserved(tmp_path: Path, slicer: Slicer) -> None:
    """A 4 x 10**8-row fill run with ``emit_from=1`` emits at most 2**17 records per step, and
    each step's memory (tracemalloc) stays within twice the bytes it reserved (3.5)."""
    c = 1 << 20
    n = 4 * 10**8 + 2 * c
    path = tmp_path / "fill.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("v", shape=(n,), dtype="f8", chunks=(c,), fillvalue=1.5)
        ds[:c] = np.arange(c, dtype=np.float64)
        ds[n - c :] = -np.arange(c, dtype=np.float64)
    top = d.top_level(n)
    sink = MemorySink(keep=False)
    per_write: list[tuple[int, int]] = []  # (step, records)
    reserved: dict[int, int] = {}
    step = [0]
    holder: dict[str, ps.ScanState] = {}

    def on_write(delta: d.PyramidLevel) -> None:
        per_write.append((step[0], delta.count))
        state = holder["state"]
        reserved[step[0]] = max(reserved.get(step[0], 0), state.lease.nbytes - state.temp_bytes)

    sink.on_write = on_write
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/v")
        spec = scan_spec(
            "/v",
            [ColumnRef("/v")],
            n,
            emit_from=1,
            ui_from=top,
            file_levels=tuple(range(1, top + 1)),
        )
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=sink)
        holder["state"] = state
        peaks: dict[int, int] = {}
        tracemalloc.start()
        try:
            more = True
            while more:
                step[0] += 1
                tracemalloc.reset_peak()
                base = tracemalloc.get_traced_memory()[0]
                more = ps.scan_step(state, slicer, handle, check=no_check)
                peaks[step[0]] = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        result = ps.scan_result(state)
        ps.close_scan(state)
    per_step: dict[int, int] = {}
    for s, count in per_write:
        per_step[s] = per_step.get(s, 0) + count
    fill_steps = [s for s, r in reserved.items() if r > 0]
    assert len(fill_steps) >= 4 * 10**8 // ((1 << 17) * 64)  # the run was split
    assert max(per_step.values()) <= ps.SCAN_FILL_STEP_RECORDS
    for s in fill_steps:
        assert peaks[s] <= 2 * reserved[s], (s, peaks[s], reserved[s])
    assert sink.records == sum(d.level_count(n, lv) for lv in range(1, top + 1))
    cs = result.stats[0]
    assert cs.n_finite == n
    assert (cs.min, cs.max) == (-(c - 1.0), c - 1.0)


def test_temporaries_stay_within_the_reservation(tmp_path: Path, slicer: Slicer) -> None:
    """Feeding one compute slice (pyramid, moments, sortedness) allocates at most
    ``SCAN_TEMP_FACTOR`` times the slice's bytes (tracemalloc, within 25 %), which is what the
    scan reserved [DC21]."""
    rng = np.random.default_rng(21)
    m = ps.SCAN_COMPUTE_SLICE
    cases: dict[str, Array] = {
        "f8": rng.standard_normal(m),
        "f8_nan": np.where(rng.random(m) < 0.01, np.nan, rng.standard_normal(m)),
        "f8_all_nan": np.full(m, np.nan),
        "i8": rng.integers(-(2**62), 2**62, m),
        "u8": rng.integers(2**63, 2**64 - 1, m, dtype=np.uint64),
    }
    path = tmp_path / "temps.h5"
    with h5py.File(path, "w") as f:
        for name, values in cases.items():
            f.create_dataset(name, data=values)
    with open_file(path, slicer.budget) as handle:
        for name, values in cases.items():
            cols = specs_of(handle, slicer, f"/{name}")
            spec = scan_spec(f"/{name}", [ColumnRef(f"/{name}")], m, roles=("x",))
            state = ps.plan_scan(slicer, handle, spec, columns=cols)
            assert state.temp_bytes >= ps.SCAN_TEMP_FACTOR * SLICE_BYTES
            view = values[:]
            gc.collect()
            tracemalloc.start()
            try:
                base = tracemalloc.get_traced_memory()[0]
                ps._feed_scan(state, 0, m, {0: view}, [0])
                peak = tracemalloc.get_traced_memory()[1] - base
            finally:
                tracemalloc.stop()
            ps.close_scan(state)
            assert peak <= 1.25 * ps.SCAN_TEMP_FACTOR * SLICE_BYTES, (name, peak)


def test_refused_reservations_offer_a_raise(tmp_path: Path) -> None:
    """Temporaries that do not fit raise ``BudgetExceededError`` with the raise that lets them
    through; with that raise the scan plans."""
    budget = MemoryBudget(4 * MiB)
    slicer = Slicer(budget)
    path = tmp_path / "small.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(1000, dtype=np.float64))
    try:
        with open_file(path, budget) as handle:
            cols = specs_of(handle, slicer, "/v")
            spec = scan_spec("/v", [ColumnRef("/v")], 1000)
            with pytest.raises(BudgetExceededError) as caught:
                ps.plan_scan(slicer, handle, spec, columns=cols)
            amount = required_raise(caught.value)
            assert amount is not None
            assert amount > 0
            assert budget.used(READ_SCRATCH) == 0
            raised = replace(spec, allow_temporary_budget=amount)
            run = run_scan(slicer, handle, raised, cols)
            assert run.result.stats[0].n_finite == 1000
            view = RangeSpec(VIEW, 1, 1, "/v", (ColumnRef("/v"),), None, 0.0, 1000.0, 0, 1000,
                             d.PixelGrid(0.0, 100.0))  # fmt: skip
            axis = pa.axis_for(cols[0], d.Selector.VALUE)
            with pytest.raises(BudgetExceededError) as caught_view:
                ps.plan_range(slicer, handle, view, columns=cols, axes=[axis])
            assert (required_raise(caught_view.value) or 0) > 0
    finally:
        slicer.close()
    assert budget.used(READ_SCRATCH) == 0


# ------------------------------------------------------------------------------ the sink
def test_the_sink_gets_the_file_levels_of_the_first_column(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    path = fixtures.path("big_table", "big_table.h5")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        n = 262_144
        refs = [ColumnRef("/table", member=("value",)), ColumnRef("/table", member=("id",))]
        sink = MemorySink()
        spec = scan_spec("/table", refs, n, emit_from=1, ui_from=2, file_levels=(1, 2))
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=sink)
        partials = 0
        while ps.scan_step(state, slicer, handle, check=no_check):
            partials += ps.scan_partial(state, now=time.monotonic()) is not None
        stats, mono = ps.sink_header(state)
        result = ps.scan_result(state)
        ps.close_scan(state)
    values = table_fields(path, "value")["value"]
    levels = sink_levels(sink, n, np.dtype(np.float64))
    assert sorted(levels) == [1, 2]
    for level, got in levels.items():
        assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
    assert sink.touches == partials
    assert stats == result.stats[0]
    assert mono == {"sorted": "no", "first_break_row": orc.brute_sortedness(values).first_break_row}
    assert result.cache_path is None


def test_the_sink_gets_the_column_its_cache_key_names(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    """Wave-2 gate: a reopen caches the next column that missed while the refs keep the plot's
    order (the controller maps deltas by it), so the sink follows ``cache_key["column"]``."""
    path = fixtures.path("big_table", "big_table.h5")
    n = 262_144
    refs = [ColumnRef("/table", member=("value",)), ColumnRef("/table", member=("id",))]
    key = {"column": refs[1].cache_column(), "dtype": "int64"}
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        sink = MemorySink()
        spec = scan_spec("/table", refs, n, emit_from=1, ui_from=2, file_levels=(1, 2),
                         cache_key=key)  # fmt: skip
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=sink)
        while ps.scan_step(state, slicer, handle, check=no_check):
            pass
        stats, mono = ps.sink_header(state)
        result = ps.scan_result(state)
        ps.close_scan(state)
    ids = table_fields(path, "id")["id"]
    levels = sink_levels(sink, n, np.dtype(np.int64))
    assert sorted(levels) == [1, 2]
    for level, got in levels.items():
        assert orc.compare_records(records(got), orc.reduceat_level(ids, level)) == []
    assert stats == result.stats[1]
    assert mono["sorted"] == orc.brute_sortedness(ids).sorted


def test_a_failing_sink_propagates_and_the_scan_goes_on(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    """A ``LevelSink`` whose ``write`` raises ``OSError`` propagates it; after
    ``detach_sink`` the scan finishes with every record of the UI levels."""
    path = fixtures.path("big_table", "big_table.h5")
    n = 262_144
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        refs = [ColumnRef("/table", member=("value",))]
        spec = scan_spec("/table", refs, n, emit_from=1, ui_from=1, file_levels=(1, 2))
        sink = MemorySink(fail_after=0)
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=sink)
        with pytest.raises(OSError, match="No space left"):
            ps.scan_step(state, slicer, handle, check=no_check)
        ps.detach_sink(state)
        partials = []
        while True:
            p = ps.scan_partial(state, now=time.monotonic())
            if p is not None:
                partials.append(p)
            if not ps.scan_step(state, slicer, handle, check=no_check):
                break
        run = Run(ps.scan_result(state), partials, 0)
        ps.close_scan(state)
    values = table_fields(path, "value")["value"]
    for level, got in assemble(run, 0, n, np.dtype(np.float64)).items():
        assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
    check_stats(run.result.stats[0], values)


# ------------------------------------------------------------------------------ histograms, density
def test_histogram_of_unknown_range_takes_two_passes(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    path = fixtures.path("big_table", "big_table.h5")
    n = 262_144
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        refs = [ColumnRef("/table", member=("value",))]
        spec = scan_spec("/table", refs, n, pyramid=False, hist=HistSpec(None, None, integer=False))
        run = run_scan(slicer, handle, spec, cols)
    values = table_fields(path, "value")["value"]
    approximate = [p.hist for p in run.partials if p.hist is not None and not p.hist.exact]
    assert approximate  # pass 1 shows the adaptive histogram
    assert all(p.passes == 2 for p in run.partials)
    assert {p.pass_no for p in run.partials} == {1, 2}
    assert all(p.deltas == ((),) for p in run.partials)
    hist = run.result.hist
    assert hist is not None
    assert hist.exact
    lo, hi = float(values.min()), float(values.max())
    want = orc.brute_histogram(values, lo, hi, st.FINE_BINS)
    assert (hist.lo, hist.hi) == (lo, hi)
    assert np.array_equal(hist.counts, want.counts)
    assert (hist.n_finite, hist.n_nan, hist.n_inf, hist.below, hist.above) == (n, 0, 0, 0, 0)
    rebinned = approximate[-1]
    assert abs(int(rebinned.counts.sum()) - rebinned.n_finite) <= st.FINE_BINS // 2


def test_histogram_with_fill_runs_and_known_range(fixtures: FixtureStore, slicer: Slicer) -> None:
    """A fill-dominated column (``/sparse`` column 0, fill -1.0) counts its fill rows by
    arithmetic in both passes; an integer column with known statistics takes one pass."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    n = 1_049_076
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/sparse")
        ref = ColumnRef("/sparse", axis=0, index=(0, 0))
        spec = scan_spec("/sparse", [ref], n, pyramid=False, hist=HistSpec(None, None, False))
        run = run_scan(slicer, handle, spec, cols)
    values = direct(path, "/sparse", (slice(None), 0))
    hist = run.result.hist
    assert hist is not None
    want = orc.brute_histogram(values, float(values.min()), float(values.max()), st.FINE_BINS)
    assert np.array_equal(hist.counts, want.counts)
    assert hist.n_finite == n

    table = fixtures.path("big_table", "big_table.h5")
    with open_file(table, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        ids = table_fields(table, "id")["id"]
        m = st.Moments()
        m.update(ids)
        known = m.result(rows=ids.shape[0], exact=True)
        spec = scan_spec(
            "/table",
            [ColumnRef("/table", member=("id",))],
            ids.shape[0],
            pyramid=False,
            hist=HistSpec(None, None, True),
            known_stats=(known,),
        )
        run = run_scan(slicer, handle, spec, cols)
    hist = run.result.hist
    assert hist is not None
    assert hist.integer
    assert all(p.passes == 1 for p in run.partials)
    direct_hist = st.IntHistogram(int(ids.min()), int(ids.max()))
    direct_hist.update(ids)
    assert np.array_equal(hist.counts, direct_hist.counts)
    assert hist.width == direct_hist.width
    assert hist.n_finite == ids.shape[0]


def test_density_of_two_fields(fixtures: FixtureStore, slicer: Slicer) -> None:
    """big_table ``id`` against ``value`` (one read group), ranges found by pass 1: the grid
    equals ``np.histogram2d`` [DC18]."""
    path = fixtures.path("big_table", "big_table.h5")
    n = 262_144
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        refs = [ColumnRef("/table", member=("id",)), ColumnRef("/table", member=("value",))]
        spec = scan_spec(
            "/table", refs, n, roles=("x", "y"), pyramid=False,
            density=DensitySpec(None, None, 64, 48),
        )  # fmt: skip
        run = run_scan(slicer, handle, spec, cols)
    data = table_fields(path, "id", "value")
    x, y = data["id"].astype(np.float64), data["value"]
    snap = run.result.density
    assert snap is not None
    assert snap.counts.shape == (48, 64)
    want = orc.brute_density(
        x, y, x_range=(x.min(), x.max()), y_range=(y.min(), y.max()), nx=64, ny=48
    )
    assert np.array_equal(snap.counts, want.counts)
    assert (snap.n_in, snap.n_dropped, snap.n_nonpositive) == (n, 0, 0)
    assert any(p.density is not None for p in run.partials)


def test_density_across_datasets_with_log_axes(tmp_path: Path, slicer: Slicer) -> None:
    """X and Y in two datasets with different chunks are read in lockstep; on log axes the
    pairs with a coordinate <= 0 are counted apart; with known ranges it takes one pass."""
    rng = np.random.default_rng(3)
    n = 300_000
    x = np.cumsum(rng.random(n)) - 50.0
    y = rng.lognormal(size=n)
    y[rng.random(n) < 0.01] = -1.0
    y[rng.random(n) < 0.01] = np.nan
    path = tmp_path / "pairs.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=x, chunks=(70_000,))
        f.create_dataset("y", data=y, chunks=(110_000,), shuffle=True, compression="gzip")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/x")
        refs = [ColumnRef("/x"), ColumnRef("/y")]
        for known in (False, True):
            spec_d = DensitySpec(
                (0.0, math.log10(x.max())) if known else None,
                (-3.0, 2.0) if known else None,
                80,
                60,
                log_x=True,
                log_y=True,
            )
            spec = scan_spec("/x", refs, n, roles=("x", "y"), pyramid=False, density=spec_d)
            # Two datasets: the scan of a density reads one dataset's columns; here both columns
            # are passed and grouped per dataset (the lockstep path).
            run = run_scan(slicer, handle, spec, cols)
            snap = run.result.density
            assert snap is not None
            px, py = x[np.isfinite(x) & (x > 0)], y[np.isfinite(y) & (y > 0)]
            lx = (math.log10(px.min()), math.log10(px.max()))  # each column's own range
            ly = (math.log10(py.min()), math.log10(py.max()))
            x_range = snap.x_range if known else lx
            y_range = snap.y_range if known else ly
            want = orc.brute_density(
                x, y, x_range=x_range, y_range=y_range, nx=80, ny=60, log_x=True, log_y=True
            )
            assert np.array_equal(snap.counts, want.counts), known
            assert (snap.n_in, snap.n_dropped, snap.n_nonpositive) == (
                want.n_in,
                want.n_dropped,
                want.n_nonpositive,
            )
            assert all(p.passes == (1 if known else 2) for p in run.partials)


# ------------------------------------------------------------------------------ range M4
def x_reference(
    xc: NDArray[np.float64],
    y: Array,
    i0: int,
    i1: int,
    spec: RangeSpec,
) -> orc.BruteRecords:
    """M4 by X over the finite-X rows of each bucket (``brute_x_buckets`` on the plot
    coordinates); the rows whose X is not finite take the bucket of the last finite X before
    them (or the first finite one) and count in its ``nbad`` [CS3][DC20]."""
    g = spec.grid
    bounds = orc.brute_boundaries(
        spec.x0, spec.x1, g.left_dev, g.width_dev, stride=g.stride, log_x=g.log_x
    )
    k = len(bounds) - 1
    xs = xc[i0:i1]
    buckets = orc.brute_x_buckets(xs, bounds)
    bad = ~np.isfinite(xs)
    filled = orc.brute_fill_forward(xs)
    ff = orc.brute_x_buckets(filled, bounds)
    yv = orc.agg_values(y)
    cols: dict[str, list[Any]] = {name: [] for name in orc.M4_FIELDS}
    for b in range(k):
        rows = np.flatnonzero(buckets == b) + i0
        if rows.shape[0] == 0:
            continue
        vals = yv[rows]
        finite = ~orc.nonfinite(vals, nat=True)
        extra = int(np.count_nonzero(bad & (ff == b)))
        cols["start"].append(int(rows[0]))
        cols["stop"].append(int(rows[-1]) + 1)
        cols["first"].append(vals[0])
        cols["last"].append(vals[-1])
        cols["nbad"].append(int(np.count_nonzero(~finite)) + extra)
        if finite.any():
            fv = vals[finite]
            fr = rows[finite]
            cols["vmin"].append(fv.min())
            cols["vmax"].append(fv.max())
            cols["imin"].append(int(fr[int(np.argmin(fv))]))
            cols["imax"].append(int(fr[int(np.argmax(fv))]))
        else:
            cols["vmin"].append(orc._none_value(yv.dtype))
            cols["vmax"].append(orc._none_value(yv.dtype))
            cols["imin"].append(-1)
            cols["imax"].append(-1)
    order = np.argsort(np.array(cols["start"], dtype=np.int64), kind="stable")
    ints = {"start", "stop", "imin", "imax", "nbad"}
    arrays = [
        np.array(cols[name], dtype=np.int64 if name in ints else yv.dtype)[order]
        for name in orc.M4_FIELDS
    ]
    return orc.BruteRecords(*arrays)


def run_range(
    slicer: Slicer,
    handle: FileHandle,
    spec: RangeSpec | ViewRequest,
    columns: Sequence[ColumnSpec],
    axes: Sequence[pa.AxisSpec],
    *,
    rows: tuple[int, int] | None = None,
    check: Callable[[], None] = no_check,
) -> tuple[list[d.BucketRecords], tuple[d.LinePoints, ...]]:
    state = ps.plan_range(slicer, handle, spec, columns=columns, axes=axes, rows=rows)
    steps = 0
    while ps.range_step(state, slicer, handle, check=check):
        steps += 1
    assert not ps.range_step(state, slicer, handle, check=check)
    if state.x is None:
        got = [acc.result() for acc in state.accs]
    else:
        got = []
        for t in state.tracks:
            parts = [*t.parts, *([t.carry] if t.carry is not None else [])]
            got.append(d.BucketRecords.concat(parts) if parts else d.BucketRecords.empty(
                np.dtype(np.float64)))  # fmt: skip
    points = ps.range_points(state)
    ps.close_range(state)
    return got, points


def x_series(kind: str, n: int, rng: np.random.Generator) -> tuple[Array, Any]:
    """A monotonic X column (raw values, HDF5 dtype) with ties and, for ``*_gaps``, NaN/NaT."""
    steps = rng.integers(0, 3, n).astype(np.float64)
    rising = np.cumsum(steps) * 0.5
    x = 1e6 - rising if kind.startswith("dec") else rising
    if kind == "time_gaps":
        stamps = (np.int64(1_600_000_000) * 10**9 + (x * 1e9).astype(np.int64)).view("M8[ns]")
        stamps = stamps.copy()
        stamps[rng.random(n) < 0.03] = np.datetime64("NaT", "ns")
        stamps[:300] = np.datetime64("NaT", "ns")
        return stamps, h5py.opaque_dtype(np.dtype("M8[ns]"))
    if kind.endswith("gaps"):
        x[rng.random(n) < 0.03] = np.nan
        x[1000:1300] = np.nan
        x[:50] = np.nan
    return x, np.dtype(np.float64)


@pytest.mark.parametrize(
    ("kind", "same_group"),
    [
        *[
            (kind, same)
            for kind in ("inc", "dec", "inc_gaps", "dec_gaps")
            for same in (True, False)
        ],
        ("time_gaps", False),  # an opaque time member in a compound is not a datetime column
    ],
)
def test_range_m4_by_a_monotonic_x_equals_brute_force(
    tmp_path: Path, slicer: Slicer, kind: str, same_group: bool
) -> None:
    """M4 of a view by a monotonic X equals brute force via the buckets of the X values
    [DC20], increasing and decreasing, also with NaN/NaT gaps against brute force over the
    finite rows [CS3]; X and Y in one compound or in two datasets (lockstep reads)."""
    rng = np.random.default_rng(hash(kind) % 1000)
    n = 400_000
    x, x_type = x_series(kind, n, rng)
    y = np.cumsum(rng.standard_normal(n))
    y[rng.random(n) < 0.002] = np.nan
    y[rng.random(n) < 0.001] = np.inf
    path = tmp_path / "xy.h5"
    with h5py.File(path, "w") as f:
        if same_group:
            rec = np.empty(n, dtype=[("x", "f8"), ("y", "f8")])
            rec["x"], rec["y"] = x, y
            f.create_dataset("t", data=rec, chunks=(65_536,))
        else:
            stored = np.asarray(x).view(x_type) if kind == "time_gaps" else x
            f.create_dataset("x", data=stored, chunks=(50_000,))
            f.create_dataset("y", data=y, chunks=(80_000,), compression="gzip")
    xref = ColumnRef("/t", member=("x",)) if same_group else ColumnRef("/x")
    yref = ColumnRef("/t", member=("y",)) if same_group else ColumnRef("/y")
    with open_file(path, slicer.budget) as handle:
        xcols = specs_of(handle, slicer, xref.path)
        ycols = specs_of(handle, slicer, yref.path)
        xspec = next(s for s in xcols if s.member_path == xref.member)
        yspec = next(s for s in ycols if s.member_path == yref.member)
        xagg = pa.numeric_block(np.asarray(x), xspec, d.Selector.VALUE)
        good = np.flatnonzero(~orc.nonfinite(xagg, nat=True))
        x_axis = pa.axis_for(xspec, d.Selector.VALUE, origin=xagg[good[0]].item())
        y_axis = pa.axis_for(yspec, d.Selector.VALUE)
        xc = pa.to_coords(xagg, x_axis)
        lo_c, hi_c = float(np.nanmin(xc[good])), float(np.nanmax(xc[good]))
        for x0, x1, i0, i1 in [
            (lo_c, hi_c, 0, n),
            (lo_c + (hi_c - lo_c) * 0.3, lo_c + (hi_c - lo_c) * 0.35, 0, n),
            (lo_c + (hi_c - lo_c) * 0.1, lo_c + (hi_c - lo_c) * 0.9, 1234, n - 777),
        ]:
            grid = d.PixelGrid(58.0, 1141.0)
            spec = RangeSpec(VIEW, 1, 1, yref.path, (yref,), xref, x0, x1, i0, i1, grid)
            got, points = run_range(slicer, handle, spec, [yspec, xspec], [y_axis, x_axis])
            want = x_reference(xc, y, i0, i1, spec)
            assert orc.compare_records(got[0], want) == [], (x0, x1)
            pts = points[0]
            assert np.array_equal(pts.rows, np.sort(pts.rows)) or kind.startswith("dec")
            assert np.all(np.diff(pts.x[np.isfinite(pts.x)]) >= 0)  # served in increasing x
            finite_rows = pts.rows[np.isfinite(pts.x)]
            assert np.array_equal(pts.x[np.isfinite(pts.x)], xc[finite_rows])
            assert bool(pts.x_exact.all())


@pytest.mark.parametrize("stride", [1, 2])
def test_range_m4_on_a_log_grid_equals_brute_force(
    tmp_path: Path, slicer: Slicer, stride: int
) -> None:
    """Row-index X on a log grid: the edges equal the oracle's per-boundary edges and the
    records brute force over them; an X column on a log grid likewise."""
    rng = np.random.default_rng(11)
    n = 1_000_000
    y = np.cumsum(rng.standard_normal(n))
    x = np.cumsum(rng.random(n)) + 1.0
    path = tmp_path / "log.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("y", data=y, chunks=(131_072,))
        f.create_dataset("x", data=x, chunks=(100_000,))
    grid = d.PixelGrid(26.3, 1172.7, stride=stride, log_x=True)
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/y")
        axis = pa.axis_for(cols[0], d.Selector.VALUE)
        x0, x1 = 0.0, math.log10(n)
        spec = RangeSpec(VIEW, 1, 1, "/y", (ColumnRef("/y"),), None, x0, x1, 1, n, grid)
        got, points = run_range(slicer, handle, spec, cols, [axis])
        edges = orc.brute_pixel_edges(x0, x1, 26.3, 1172.7, n, stride=stride, log_x=True)
        edges = np.unique(np.clip(edges, 1, n))
        assert orc.compare_records(got[0], orc.brute_m4(y[1:], 1, edges)) == []
        want_pts = d.line_points(as_records(orc.brute_m4(y[1:], 1, edges)))
        assert np.array_equal(points[0].x, want_pts.x)
        assert np.array_equal(points[0].y, want_pts.y, equal_nan=True)

        xcols = specs_of(handle, slicer, "/x")
        x_axis = pa.axis_for(xcols[0], d.Selector.VALUE)
        lx0, lx1 = math.log10(x[0]), math.log10(x[-1])
        spec_x = RangeSpec(VIEW, 1, 2, "/y", (ColumnRef("/y"),), ColumnRef("/x"), lx0, lx1, 0, n,
                           grid)  # fmt: skip
        got_x, _ = run_range(slicer, handle, spec_x, [cols[0], xcols[0]], [axis, x_axis])
        assert orc.compare_records(got_x[0], x_reference(x, y, 0, n, spec_x)) == []


def test_view_requests_use_the_block_cache_and_unresolved_rows(
    fixtures: FixtureStore, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``ViewRequest`` (I/O thread) reads through the block cache; ``rows`` limits the read
    to the unresolved rows, whose buckets equal brute force; 2-D columns of one chunk column
    share one read."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    n = 1_049_076
    refs = (ColumnRef("/sparse", axis=0, index=(0, 0)), ColumnRef("/sparse", axis=0, index=(0, 7)))
    grid = d.PixelGrid(0.0, 1000.0)
    spec = ViewRequest(VIEW, 1, 5, 1, refs, None, 0.0, 4096.0, 0, 4096, grid, (2, 2), (None, None))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/sparse")
        axis = pa.axis_for(cols[0], d.Selector.VALUE)
        spy = Spy(slicer, monkeypatch)
        got, points = run_range(slicer, handle, spec, cols, [axis, axis], rows=(100, 900),
                                check=spy.check)  # fmt: skip
    assert spy.requests
    assert all(r.use_cache for r in spy.requests)
    assert {selected(r, 1) for r in spy.requests} == {slice(0, 8)}
    assert all(selected(r, 0).start >= 100 and selected(r, 0).stop <= 900 for r in spy.requests)
    edges = orc.brute_pixel_edges(0.0, 4096.0, 0.0, 1000.0, n)
    edges = np.unique(np.clip(edges, 100, 900))
    for i, c in enumerate((0, 7)):
        values = direct(path, "/sparse", (slice(0, 1000), c))
        assert orc.compare_records(got[i], orc.brute_m4(values[100:900], 100, edges)) == []
        assert points[i].rows.min() >= 100
        assert points[i].rows.max() < 900


def test_range_needs_axes_and_equal_lengths(tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "lengths.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("a", data=np.arange(10.0))
        f.create_dataset("b", data=np.arange(12.0))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/a")
        axis = pa.axis_for(cols[0], d.Selector.VALUE)
        grid = d.PixelGrid(0.0, 10.0)
        spec = RangeSpec(VIEW, 1, 1, "/a", (ColumnRef("/a"),), ColumnRef("/b"), 0.0, 9.0, 0, 10,
                         grid)  # fmt: skip
        with pytest.raises(ValueError, match="axes"):
            ps.plan_range(slicer, handle, spec, columns=cols, axes=[axis])
        with pytest.raises(TinyH5Error) as caught:
            ps.plan_range(slicer, handle, spec, columns=cols, axes=[axis, axis])
        assert str(caught.value) == (
            "'/b' has 12 values; this plot has 10 rows. Only datasets of the same length can be "
            "plotted together."
        )
        bad_scan = scan_spec("/a", [ColumnRef("/a")], 11)
        with pytest.raises(TinyH5Error, match="'/a' has 10 values; this plot has 11 rows"):
            ps.plan_scan(slicer, handle, bad_scan, columns=cols)
    assert slicer.budget.used(READ_SCRATCH) == 0


# ------------------------------------------------------------------------------ coarse preview
def test_coarse_steps_decode_one_chunk_each(
    tmp_path: Path, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eight refs in eight gzip datasets with 8 MiB chunks: every coarse step decodes one chunk
    (one span of one read group), the datasets take turns, and the records equal brute force
    over the span's even buckets."""
    c = 1 << 20
    rows = 2 * c
    path = tmp_path / "eight.h5"
    with h5py.File(path, "w") as f:
        for k in range(8):
            f.create_dataset(f"d{k}", data=series_values(k, rows + k), chunks=(c,),
                             compression="gzip")  # fmt: skip
    refs = tuple(ColumnRef(f"/d{k}") for k in range(8))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/d0")
        fills = [slicer.fill_runs(handle, r.path, axis=0, index=(0,)) for r in refs]
        spy = Spy(slicer, monkeypatch)
        request = CoarseRequest(VIEW, 1, 1, refs, rows, 400.0)
        state = ps.plan_coarse(slicer, handle, request, columns=[cols] * 8, fills=fills)
        spans = []
        while True:
            spy.next_step()
            span = ps.coarse_step(state, slicer, handle)
            if span is None:
                break
            spans.append(span)
        ps.close_coarse(state)
    assert len(spans) == state.spans_total == 16
    per_step: dict[int, set[tuple[str, object]]] = {}
    for r in spy.decoded():
        per_step.setdefault(r.step, set()).add((r.path, r.chunk))
    assert all(len(chunks) == 1 for chunks in per_step.values())
    assert len(per_step) == 16
    assert all(not r.use_cache for r in spy.requests)
    order = [(s.path, s.r0) for s in spans]
    assert order == [(f"/d{k}", 0) for k in range(8)] + [(f"/d{k}", c) for k in range(8)]
    for s in spans:
        k = int(s.path[2:])
        values = series_values(k + s.r0, k + s.r1)
        edges = d.even_edges(s.r0, s.r1, min(s.r1 - s.r0, ps.COARSE_SPAN_BUCKETS))
        assert orc.compare_records(s.records[0], orc.brute_m4(values, s.r0, edges)) == []


def test_bigchunk_spans_are_skipped_and_fill_spans_come_first(
    fixtures: FixtureStore, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/bigchunk_128m``'s chunk exceeds ``COARSE_CHUNK_MAX_BYTES``: its read span is counted
    as skipped and never read; its unwritten rows come as a constant span. ``/sparse``
    columns 0 and 5 form one read group whose fill run is one constant span."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    with open_file(path, slicer.budget) as handle:
        big = specs_of(handle, slicer, "/bigchunk_128m")
        sparse = specs_of(handle, slicer, "/sparse")
        spy = Spy(slicer, monkeypatch)
        ref = ColumnRef("/bigchunk_128m", axis=0, index=(0, 0))
        fill = slicer.fill_runs(handle, ref.path, axis=0, index=ref.index)
        state = ps.plan_coarse(
            slicer, handle, CoarseRequest(VIEW, 1, 1, (ref,), 8192, 400.0), columns=[big],
            fills=[fill],
        )  # fmt: skip
        spans = []
        while (span := ps.coarse_step(state, slicer, handle)) is not None:
            spans.append(span)
        assert not spy.reads
        assert state.skipped == 1
        assert [(s.r0, s.r1, s.constant) for s in spans] == [(4096, 8192, True)]
        assert spans[0].records[0].vmin.tolist() == [0.0]
        assert spans[0].records[0].nbad.tolist() == [0]
        ps.close_coarse(state)

        refs = (ColumnRef("/sparse", index=(0, 0)), ColumnRef("/sparse", index=(0, 5)))
        fills = [slicer.fill_runs(handle, "/sparse", axis=0, index=r.index) for r in refs]
        state = ps.plan_coarse(
            slicer, handle, CoarseRequest(VIEW, 1, 1, refs, 1_049_076, 400.0),
            columns=[sparse, sparse], fills=fills,
        )  # fmt: skip
        spans = []
        while (span := ps.coarse_step(state, slicer, handle)) is not None:
            spans.append(span)
        ps.close_coarse(state)
    assert [s.constant for s in spans] == [True, False, False]
    assert all(s.refs == (0, 1) and len(s.records) == 2 for s in spans)
    assert (spans[0].r0, spans[0].r1) == (1024, 1_048_576)
    assert spans[0].records[1].first.tolist() == [-1.0]
    for s in spans[1:]:
        for i, col in enumerate((0, 5)):
            values = direct(path, "/sparse", (slice(s.r0, s.r1), col))
            edges = d.even_edges(s.r0, s.r1, min(s.r1 - s.r0, ps.COARSE_SPAN_BUCKETS))
            assert orc.compare_records(s.records[i], orc.brute_m4(values, s.r0, edges)) == []


# ------------------------------------------------------------------------------ edge cases
def test_edge_datasets(tmp_path: Path, slicer: Slicer) -> None:
    """Zero rows, one row, all NaN, uint64 near 2**64, NaT times, compact and virtual data,
    scalar and null datasets."""
    path = tmp_path / "edges.h5"
    rng = np.random.default_rng(5)
    u8 = rng.integers(2**63 + 5, 2**64 - 1, 5000, dtype=np.uint64, endpoint=True)
    stamps = (rng.integers(0, 10**12, 5000) + 1_600_000_000 * 10**9).view("M8[ns]").copy()
    stamps[rng.random(5000) < 0.05] = np.datetime64("NaT", "ns")
    with h5py.File(path, "w") as f:
        f.create_dataset("empty", shape=(0,), dtype="f8")
        f.create_dataset("one", data=np.array([3.5]))
        f.create_dataset("nan", data=np.full(1000, np.nan))
        f.create_dataset("u8", data=u8, chunks=(700,))
        f.create_dataset("time", data=stamps.view(h5py.opaque_dtype(stamps.dtype)))
        f.create_dataset("scalar", data=1.0)
        f.create_dataset("null", data=h5py.Empty("f8"))
        f.create_dataset("text", data=np.array([b"a", b"b"]))
        layout = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        layout.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((40,))
        dsid = h5py.h5d.create(f.id, b"compact", h5py.h5t.NATIVE_DOUBLE, space, dcpl=layout)
        dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, np.arange(40, dtype=np.float64))
    with open_file(path, slicer.budget) as handle:
        for name, n in [("empty", 0), ("one", 1), ("nan", 1000), ("compact", 40)]:
            cols = specs_of(handle, slicer, f"/{name}")
            run = run_scan(slicer, handle, scan_spec(f"/{name}", [ColumnRef(f"/{name}")], n), cols)
            values = direct(path, f"/{name}")
            check_stats(run.result.stats[0], values)
            levels = assemble(run, 0, n, np.dtype(np.float64))
            for level, got in levels.items():
                assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
            if n == 0:
                assert run.steps == 1
                assert all(lv.count == 0 for lv in run.result.deltas[0])
        cols = specs_of(handle, slicer, "/u8")
        run = run_scan(
            slicer, handle, scan_spec("/u8", [ColumnRef("/u8")], 5000, roles=("x",)), cols
        )
        for level, got in assemble(run, 0, 5000, np.dtype(np.uint64)).items():
            assert orc.compare_records(records(got), orc.reduceat_level(u8, level)) == []
        assert (run.result.stats[0].min, run.result.stats[0].max) == (int(u8.min()), int(u8.max()))
        assert run.result.monotonic == orc.brute_sortedness(u8).sorted
        cols = specs_of(handle, slicer, "/time")
        assert cols[0].kind == "datetime64"
        run = run_scan(slicer, handle, scan_spec("/time", [ColumnRef("/time")], 5000, roles=("x",)),
                       cols)  # fmt: skip
        counts = stamps.view(np.int64)
        for level, got in assemble(run, 0, 5000, np.dtype(np.int64)).items():
            want = orc.reduceat_level(counts, level, nat=True)
            assert orc.compare_records(records(got), want) == []
        check_stats(run.result.stats[0], counts, nat=True)
        want_sorted = orc.brute_sortedness(counts, nat=True)
        assert run.result.monotonic == want_sorted.sorted
        assert run.result.first_break_row == want_sorted.first_break_row
        scalar_cols = specs_of(handle, slicer, "/scalar")
        with pytest.raises(SelectionError):
            ps.plan_scan(slicer, handle, scan_spec("/scalar", [ColumnRef("/scalar")], 1),
                         columns=scalar_cols)  # fmt: skip
        null_cols = specs_of(handle, slicer, "/null")
        with pytest.raises(SelectionError):
            ps.plan_scan(slicer, handle, scan_spec("/null", [ColumnRef("/null")], 0),
                         columns=null_cols)  # fmt: skip
        text_cols = specs_of(handle, slicer, "/text")
        with pytest.raises(ValueError, match="cannot be plotted"):
            ps.plan_scan(slicer, handle, scan_spec("/text", [ColumnRef("/text")], 2),
                         columns=text_cols)  # fmt: skip
    assert slicer.budget.used(READ_SCRATCH) == 0


def test_virtual_and_constant_datasets(fixtures: FixtureStore, slicer: Slicer) -> None:
    """A virtual dataset (no fill runs) is read in windows, one ref per group; an unallocated
    contiguous column of 2.68 x 10**10 rows is scanned by arithmetic alone."""
    zoo = fixtures.path("zoo", "zoo.h5")
    with open_file(zoo, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/vds/good")
        refs = [ColumnRef("/vds/good", index=(0, 3)), ColumnRef("/vds/good", index=(0, 4))]
        state = ps.plan_scan(slicer, handle, scan_spec("/vds/good", refs, 400), columns=cols)
        assert len(state.groups) == 2
        ps.close_scan(state)
        run = run_scan(slicer, handle, scan_spec("/vds/good", refs, 400), cols)
        data = direct(zoo, "/vds/good")
        for i, c in enumerate((3, 4)):
            values = data[:, c]
            for level, got in assemble(run, i, 400, np.dtype(np.float32)).items():
                assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == []
            check_stats(run.result.stats[i], values)
    contig = fixtures.path("huge_contig", "huge_contig.h5")
    n = 26_843_545_600
    with open_file(contig, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/contig_200g")
        spec = scan_spec("/contig_200g", [ColumnRef("/contig_200g")], n, emit_from=4, ui_from=5,
                         roles=("x",))  # fmt: skip
        started = time.perf_counter()
        run = run_scan(slicer, handle, spec, cols)
        elapsed = time.perf_counter() - started
    cs = run.result.stats[0]
    assert (cs.n_finite, cs.min, cs.max, cs.std) == (n, -2.0, -2.0, 0.0)
    assert run.result.monotonic == "constant"
    assert elapsed < 10.0
    levels = assemble(run, 0, n, np.dtype(np.float64))
    assert sorted(levels) == list(range(5, d.top_level(n) + 1))
    assert all(bool(np.all(lv.vmin == -2.0)) for lv in levels.values())


def test_dropped_states_release_their_leases_without_gc(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    """A scan, view or preview state dropped mid-way (a cancelled or stale continuation) frees
    its reservations by reference counting alone (rule 42)."""
    path = fixtures.path("big_table", "big_table.h5")
    budget = slicer.budget
    gc.collect()
    gc.disable()
    try:
        with open_file(path, budget) as handle:
            cols = specs_of(handle, slicer, "/table")
            start = budget.used(READ_SCRATCH)
            ref = ColumnRef("/table", member=("value",))
            state = ps.plan_scan(slicer, handle, scan_spec("/table", [ref], 262_144), columns=cols)
            assert ps.scan_step(state, slicer, handle, check=no_check)
            assert budget.used(READ_SCRATCH) > start
            del state
            assert budget.used(READ_SCRATCH) == start
            axis = pa.axis_for(cols[0], d.Selector.VALUE)
            view = RangeSpec(VIEW, 1, 1, "/table", (ref,), None, 0.0, 262_144.0, 0, 262_144,
                             d.PixelGrid(0.0, 1200.0))  # fmt: skip
            rstate = ps.plan_range(slicer, handle, view, columns=cols, axes=[axis])
            assert ps.range_step(rstate, slicer, handle, check=no_check)
            del rstate
            assert budget.used(READ_SCRATCH) == start
            fill = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
            cstate = ps.plan_coarse(
                slicer, handle, CoarseRequest(VIEW, 1, 1, (ref,), 262_144, 400.0),
                columns=[cols], fills=[fill],
            )  # fmt: skip
            assert ps.coarse_step(cstate, slicer, handle) is not None
            del cstate
            assert budget.used(READ_SCRATCH) == start
    finally:
        gc.enable()


def test_partials_follow_their_cadence(fixtures: FixtureStore, slicer: Slicer) -> None:
    """``scan_partial`` returns ``None`` until ``partial_ms`` passed since the plan or the last
    partial, then the new records once; a closed scan gives none."""
    path = fixtures.path("big_table", "big_table.h5")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        ref = ColumnRef("/table", member=("value",))
        spec = scan_spec("/table", [ref], 262_144, partial_ms=100.0, hist_ms=250.0)
        state = ps.plan_scan(slicer, handle, spec, columns=cols)
        t0 = time.monotonic()
        assert ps.scan_partial(state, now=t0) is None or time.monotonic() - t0 > 0.1
        assert ps.scan_step(state, slicer, handle, check=no_check)
        later = time.monotonic() + 0.15
        p = ps.scan_partial(state, now=later)
        assert p is not None
        assert p.pid > 0
        assert p.hist is None  # no histogram in a line scan
        assert sum(lv.count for lv in p.deltas[0]) > 0
        assert ps.scan_partial(state, now=later + 0.05) is None
        q = ps.scan_partial(state, now=later + 0.11)
        assert q is not None
        assert sum(lv.count for lv in q.deltas[0]) == 0
        assert [lv.j0 for lv in q.deltas[0]] == [lv.j0 + lv.count for lv in p.deltas[0]]
        ps.close_scan(state)
        ps.close_scan(state)
        assert ps.scan_partial(state, now=later + 1.0) is None
        with pytest.raises(ValueError, match="closed"):
            ps.scan_step(state, slicer, handle, check=no_check)


def test_fill_steps_shrink_when_memory_is_short(tmp_path: Path) -> None:
    """When a fill step's records do not fit, the step covers fewer rows (halved until they
    fit); when not even one row's records fit, the refusal offers a raise."""
    c = 1 << 16
    n = 2 * 10**8
    path = tmp_path / "short.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("v", shape=(n,), dtype="f8", chunks=(c,), fillvalue=2.5)
        ds[:c] = np.arange(c, dtype=np.float64)
    top = d.top_level(n)
    for total in (512 * MiB, 24 * MiB):
        budget = MemoryBudget(total)
        slicer = Slicer(budget)
        sink = MemorySink(keep=False)
        reserved: list[int] = []
        holder: dict[str, ps.ScanState] = {}

        def on_write(
            _: d.PyramidLevel,
            holder: dict[str, ps.ScanState] = holder,
            reserved: list[int] = reserved,
        ) -> None:
            state = holder["state"]
            reserved.append(state.lease.nbytes - state.temp_bytes)

        sink.on_write = on_write
        try:
            with open_file(path, budget) as handle:
                cols = specs_of(handle, slicer, "/v")
                spec = scan_spec("/v", [ColumnRef("/v")], n, emit_from=1, ui_from=top,
                                 file_levels=tuple(range(1, top + 1)))  # fmt: skip
                state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=sink)
                holder["state"] = state
                steps = 0
                while ps.scan_step(state, slicer, handle, check=no_check):
                    steps += 1
                result = ps.scan_result(state)
                ps.close_scan(state)
                assert result.stats[0].n_finite == n
                assert sink.records == sum(d.level_count(n, lv) for lv in range(1, top + 1))
                assert max(reserved) <= total
                if total == 512 * MiB:
                    wide_steps, wide = steps, max(reserved)
                else:
                    assert max(reserved) < wide
                    assert steps > wide_steps
                    assert budget.peak(READ_SCRATCH) <= total
        finally:
            slicer.close()
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            cols = specs_of(handle, slicer, "/v")
            spec = scan_spec("/v", [ColumnRef("/v")], n, emit_from=1, ui_from=top)
            state = ps.plan_scan(slicer, handle, spec, columns=cols)
            assert ps.scan_step(state, slicer, handle, check=no_check)  # the written chunk
            hog = budget.reserve(READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True),
                                 borrow=True)  # fmt: skip
            with pytest.raises(BudgetExceededError) as caught:
                ps.scan_step(state, slicer, handle, check=no_check)
            assert (required_raise(caught.value) or 0) > 0
            hog.release()
            assert state.lease.nbytes == state.temp_bytes
            ps.close_scan(state)
    finally:
        slicer.close()


def test_histograms_count_infinities_and_wide_integers(tmp_path: Path, slicer: Slicer) -> None:
    """±Inf and NaN are counted apart from the bins (finite values outside a known range in
    ``below``/``above``); uint64 values near 2**64 bin exactly in an integer histogram."""
    rng = np.random.default_rng(8)
    n = 200_000
    f8 = rng.standard_normal(n)
    f8[rng.random(n) < 0.01] = np.inf
    f8[rng.random(n) < 0.01] = -np.inf
    f8[rng.random(n) < 0.01] = np.nan
    u8 = rng.integers(2**64 - 50_000, 2**64 - 1, n, dtype=np.uint64, endpoint=True)
    path = tmp_path / "hist.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("f8", data=f8, chunks=(30_000,))
        f.create_dataset("u8", data=u8, chunks=(30_000,))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/f8")
        for spec_h in (HistSpec(None, None, False), HistSpec(-1.0, 1.0, False)):
            spec = scan_spec("/f8", [ColumnRef("/f8")], n, pyramid=False, hist=spec_h)
            run = run_scan(slicer, handle, spec, cols)
            hist = run.result.hist
            assert hist is not None
            finite = f8[np.isfinite(f8)]
            lo, hi = (finite.min(), finite.max()) if spec_h.lo is None else (-1.0, 1.0)
            want = orc.brute_histogram(f8, float(lo), float(hi), st.FINE_BINS)
            assert np.array_equal(hist.counts, want.counts)
            n_inf = int(np.isinf(f8).sum())
            below = int(np.count_nonzero(finite < lo))
            above = int(np.count_nonzero(finite > hi))
            assert (hist.n_inf, hist.n_nan, hist.below, hist.above) == (
                n_inf,
                int(np.isnan(f8).sum()),
                below,
                above,
            )
            assert hist.n_finite == finite.shape[0]
        cols = specs_of(handle, slicer, "/u8")
        spec = scan_spec(
            "/u8", [ColumnRef("/u8")], n, pyramid=False, hist=HistSpec(None, None, True)
        )
        run = run_scan(slicer, handle, spec, cols)
    hist = run.result.hist
    assert hist is not None
    assert hist.integer
    assert (hist.lo, hist.hi) == (int(u8.min()), int(u8.max()))
    ref = st.IntHistogram(int(u8.min()), int(u8.max()))
    ref.update(u8)
    assert np.array_equal(hist.counts, ref.counts)
    want_int = orc.int_histogram(u8, int(u8.min()), int(u8.max()), 50)
    _, shown = st.IntHistogram.display(ref, 50)
    assert np.array_equal(shown, want_int.counts)


def test_range_by_times_from_year_1_to_9999(tmp_path: Path, slicer: Slicer) -> None:
    """An X of ``M8[D]`` days from 0001-01-01 to 9999-12-31: coordinates never pass through
    nanoseconds, and the M4 by X equals brute force over its coordinates."""
    rng = np.random.default_rng(9)
    first = np.datetime64("0001-01-01", "D").astype(np.int64)
    last = np.datetime64("9999-12-31", "D").astype(np.int64)
    n = 200_000
    days = np.sort(rng.integers(first, last, n, endpoint=True)).view("M8[D]")
    y = rng.standard_normal(n).cumsum()
    path = tmp_path / "days.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("t", data=days.view(h5py.opaque_dtype(days.dtype)), chunks=(40_000,))
        f.create_dataset("y", data=y, chunks=(64_000,))
    with open_file(path, slicer.budget) as handle:
        tcols = specs_of(handle, slicer, "/t")
        ycols = specs_of(handle, slicer, "/y")
        assert tcols[0].kind == "datetime64"
        agg = pa.numeric_block(days, tcols[0], d.Selector.VALUE)
        x_axis = pa.axis_for(tcols[0], d.Selector.VALUE, origin=int(agg[0]))
        y_axis = pa.axis_for(ycols[0], d.Selector.VALUE)
        xc = pa.to_coords(agg, x_axis)
        assert np.all(np.diff(xc) >= 0)
        spec = RangeSpec(VIEW, 1, 1, "/y", (ColumnRef("/y"),), ColumnRef("/t"), float(xc[0]),
                         float(xc[-1]), 0, n, d.PixelGrid(26.3, 1172.7))  # fmt: skip
        got, points = run_range(slicer, handle, spec, [ycols[0], tcols[0]], [y_axis, x_axis])
    assert orc.compare_records(got[0], x_reference(xc, y, 0, n, spec)) == []
    assert np.array_equal(points[0].x, xc[points[0].rows])


def test_an_oversized_chunk_is_refused_with_a_raise(fixtures: FixtureStore, slicer: Slicer) -> None:
    """A column of ``/bigchunk_128m`` (128 MiB chunks) is refused by the Slicer when its first
    window is read, with the raise that would let it through [SC12]; the scan's own lease is
    all that stays reserved, and closing it returns it."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    budget = MemoryBudget(256 * MiB)
    small = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            cols = specs_of(handle, small, "/bigchunk_128m")
            ref = ColumnRef("/bigchunk_128m", index=(0, 0))
            state = ps.plan_scan(small, handle, scan_spec("/bigchunk_128m", [ref], 8192),
                                 columns=cols)  # fmt: skip
            with pytest.raises(TinyH5Error) as caught:
                ps.scan_step(state, small, handle, check=no_check)
            assert (required_raise(caught.value) or 0) > 0
            assert budget.used(READ_SCRATCH) == state.temp_bytes
            ps.close_scan(state)
            assert budget.used(READ_SCRATCH) == 0
    finally:
        small.close()


def test_cancellation_and_closed_files_leave_nothing_reserved(
    fixtures: FixtureStore, slicer: Slicer
) -> None:
    """``check()`` raising inside a window (a cancel) closes the step's generators at once; a
    file closed between steps fails the next step; either way closing the state returns
    every byte."""
    path = fixtures.path("big_table", "big_table.h5")
    budget = slicer.budget

    class Cancelled(Exception):
        pass

    calls = [0]

    def cancel_on_third() -> None:
        calls[0] += 1
        if calls[0] == 3:
            raise Cancelled

    with open_file(path, budget) as handle:
        cols = specs_of(handle, slicer, "/table")
        ref = ColumnRef("/table", member=("value",))
        state = ps.plan_scan(slicer, handle, scan_spec("/table", [ref], 262_144), columns=cols)
        with pytest.raises(Cancelled):
            ps.scan_step(state, slicer, handle, check=cancel_on_third)
        assert budget.used(READ_SCRATCH) == state.temp_bytes  # the stream's lease is gone
        ps.close_scan(state)
        assert budget.used(READ_SCRATCH) == 0
        view = RangeSpec(VIEW, 1, 1, "/table", (ref,), None, 0.0, 262_144.0, 0, 262_144,
                         d.PixelGrid(0.0, 800.0))  # fmt: skip
        rstate = ps.plan_range(
            slicer, handle, view, columns=cols, axes=[pa.axis_for(cols[1], d.Selector.VALUE)]
        )
        calls[0] = 0

        def drain() -> None:
            while ps.range_step(rstate, slicer, handle, check=cancel_on_third):
                pass

        with pytest.raises(Cancelled):
            drain()
        ps.close_range(rstate)
        assert budget.used(READ_SCRATCH) == 0
        state = ps.plan_scan(slicer, handle, scan_spec("/table", [ref], 262_144), columns=cols)
    with pytest.raises(TinyH5Error):
        ps.scan_step(state, slicer, handle, check=no_check)
    ps.close_scan(state)
    assert budget.used(READ_SCRATCH) == 0


@pytest.mark.parametrize(
    ("dtype", "part"),
    [
        ("<c16", d.Selector.ABS),
        ("<c16", d.Selector.PHASE),
        ("<c8", d.Selector.IMAG),
        ("bool", d.Selector.VALUE),
        ("<f2", d.Selector.VALUE),
        (">f8", d.Selector.VALUE),
        ("<i2", d.Selector.VALUE),
    ],
)
def test_every_numeric_kind_scans_as_its_aggregation_values(
    tmp_path: Path, slicer: Slicer, dtype: str, part: d.Selector
) -> None:
    """Complex parts, bool, float16 and big-endian floats aggregate as ``numeric_block`` gives
    them (contract 5.1); the levels equal the oracle's for the same part."""
    rng = np.random.default_rng(12)
    n = 70_000
    dt = np.dtype(dtype)
    if dt.kind == "c":
        values: Array = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
        values[rng.random(n) < 0.01] = complex(np.nan, 0.0)
    elif dt.kind == "b":
        values = rng.random(n) < 0.3
    elif dt.kind == "i":
        values = rng.integers(-30_000, 30_000, n).astype(dt)
    else:
        values = rng.standard_normal(n).astype(dt)
        values[rng.random(n) < 0.01] = np.nan
    path = tmp_path / "kinds.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=values, chunks=(9_000,))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/v")
        ref = ColumnRef("/v", part=part)
        run = run_scan(slicer, handle, scan_spec("/v", [ref], n), cols)
    selector = part.value if dt.kind == "c" else "value"
    agg = orc.agg_values(values, selector)
    for level, got in assemble(run, 0, n, agg.dtype).items():
        assert (
            orc.compare_records(records(got), orc.reduceat_level(values, level, selector=selector))
            == []
        )
    check_stats(run.result.stats[0], agg)


def test_density_with_fill_runs_of_nat_and_numbers(tmp_path: Path, slicer: Slicer) -> None:
    """Unwritten chunks of a time X (NaT fill) and a float Y (fill 1.0): the fill pairs are
    counted by arithmetic, a NaT pair as dropped, exactly as ``np.histogram2d`` drops it."""
    c = 10_000
    n = 10 * c
    rng = np.random.default_rng(13)
    opaque = h5py.opaque_dtype(np.dtype("M8[s]"))
    stamps = (np.int64(1_600_000_000) + rng.integers(0, 10**6, n)).view("M8[s]")
    y = rng.standard_normal(n)
    path = tmp_path / "natfill.h5"
    with h5py.File(path, "w") as f:
        nat = np.array(np.datetime64("NaT", "s"), dtype=opaque)
        xs = f.create_dataset("x", shape=(n,), dtype=opaque, chunks=(c,), fillvalue=nat)
        ys = f.create_dataset("y", shape=(n,), dtype="f8", chunks=(c,), fillvalue=1.0)
        for k in (0, 3, 4, 9):
            xs[k * c : (k + 1) * c] = stamps[k * c : (k + 1) * c].view(opaque)
        for k in (0, 1, 4, 7):
            ys[k * c : (k + 1) * c] = y[k * c : (k + 1) * c]
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/x")
        assert cols[0].kind == "datetime64"
        x_range = (1_600_000_000.0, 1_601_000_000.0)
        spec_d = DensitySpec(x_range, (-4.0, 4.0), 32, 16)
        spec = scan_spec("/x", [ColumnRef("/x"), ColumnRef("/y")], n, roles=("x", "y"),
                         pyramid=False, density=spec_d)  # fmt: skip
        run = run_scan(slicer, handle, spec, [cols[0], specs_of(handle, slicer, "/y")[0]])
    xv = direct(path, "/x").view(np.int64).astype(np.float64)
    xv[direct(path, "/x").view(np.int64) == d.NAT] = np.nan
    yv = direct(path, "/y")
    want = orc.brute_density(xv, yv, x_range=x_range, y_range=(-4.0, 4.0), nx=32, ny=16)
    snap = run.result.density
    assert snap is not None
    assert np.array_equal(snap.counts, want.counts)
    assert (snap.n_in, snap.n_dropped) == (want.n_in, want.n_dropped)
    assert snap.n_dropped >= 6 * c  # the NaT fill rows


@pytest.mark.parametrize("log_x", [False, True])
def test_density_against_the_row_index(tmp_path: Path, slicer: Slicer, log_x: bool) -> None:
    """A density without an X column (``roles == ("y",)``, wave-2 gate): the rows are the X
    values, read windows bin ``np.arange`` rows and fill runs count by arithmetic
    (``Density2D.update_rows``); the grid equals ``np.histogram2d`` of (row, value), row 0
    non-positive under Log X; ranges found by pass 1 and given (a zoomed X range)."""
    c = 10_000
    n = 10 * c + 123
    rng = np.random.default_rng(17)
    y = rng.standard_normal(n)
    y[5] = np.nan
    path = tmp_path / "rows.h5"
    with h5py.File(path, "w") as f:
        ys = f.create_dataset("y", shape=(n,), dtype="f8", chunks=(c,), fillvalue=0.25)
        for k in (0, 1, 4, 7, 10):
            ys[k * c : min(n, (k + 1) * c)] = y[k * c : min(n, (k + 1) * c)]
    yv = direct(path, "/y")
    rows = np.arange(n, dtype=np.float64)
    finite = yv[np.isfinite(yv)]
    found = (math.log10(n - 1) if log_x else float(n - 1), float(finite.min()), float(finite.max()))
    zoom = (math.log10(2_000.5), math.log10(81_234.0)) if log_x else (2_000.5, 81_234.0)
    for x_range, y_range in (((0.0, found[0]), None), (zoom, (-1.5, 2.0))):
        dspec = DensitySpec(x_range if y_range else None, y_range, 40, 24, log_x=log_x)
        with open_file(path, slicer.budget) as handle:
            spec = scan_spec("/y", [ColumnRef("/y")], n, roles=("y",), pyramid=False,
                             density=dspec)  # fmt: skip
            run = run_scan(slicer, handle, spec, specs_of(handle, slicer, "/y"))
        snap = run.result.density
        assert snap is not None
        want_y = y_range if y_range is not None else (found[1], found[2])
        want = orc.brute_density(
            rows, yv, x_range=x_range, y_range=want_y, nx=40, ny=24, log_x=log_x
        )
        assert snap.x_range == x_range
        assert np.array_equal(snap.counts, want.counts)
        assert (snap.n_in, snap.n_dropped, snap.n_nonpositive) == (
            want.n_in, want.n_dropped, want.n_nonpositive,
        )  # fmt: skip
        assert run.result.monotonic is None


def test_view_ranges_are_checked(tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "v.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("v", data=np.arange(100.0))
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/v")
        axis = pa.axis_for(cols[0], d.Selector.VALUE)
        ref = ColumnRef("/v")
        reversed_ = RangeSpec(VIEW, 1, 1, "/v", (ref,), None, 9.0, 1.0, 0, 100, d.PixelGrid(0, 50))
        with pytest.raises(ValueError, match="x0 <= x1"):
            ps.plan_range(slicer, handle, reversed_, columns=cols, axes=[axis])
        flat = RangeSpec(VIEW, 1, 1, "/v", (ref,), None, 0.0, 99.0, 0, 100, d.PixelGrid(3.0, 0.0))
        got, points = run_range(slicer, handle, flat, cols, [axis])
        assert got[0].n == 0
        assert points[0].x.shape == (0,)
    assert slicer.budget.used(READ_SCRATCH) == 0


# ------------------------------------------------------------------------------ 5b: array elements
def test_elements_of_one_array_member_share_one_read(
    tmp_path: Path, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Contract 4.1.5: refs to elements 0 and 2 of a ``(3,)`` float member and a scalar field
    are one read group (one request per window naming only the top-level fields, never the
    text member); each element's levels and statistics equal NumPy on ``[..., e]``; the
    dataset's specs (the array's) are turned into element specs without attributes, and the
    element's own spec is accepted as it is."""
    n = 200_000
    rng = np.random.default_rng(5)
    rec = np.zeros(n, dtype=[("block", "<f8", (3,)), ("x", "<i8"), ("note", "S4")])
    rec["block"] = rng.standard_normal((n, 3))
    rec["block"][rng.random(n) < 0.01, 2] = np.nan
    rec["x"] = np.arange(n)
    path = tmp_path / "blocks.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("t", data=rec, chunks=(32_768,))
    refs = [
        ColumnRef("/t", ("block",), element=0),
        ColumnRef("/t", ("block",), element=2, name="third"),
        ColumnRef("/t", ("x",)),
    ]
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/t")
        spy = Spy(slicer, monkeypatch)
        spec = scan_spec("/t", refs, n, roles=("y", "y", "x"))
        run = run_scan(slicer, handle, spec, cols, check=spy.check, before_step=spy.next_step)
        spy.assert_checked_before_every_read()
        requests = list(spy.requests)
        own = [ps.column_of_ref(r, cols) for r in refs]
        assert [s.kind for s in own] == ["float", "float", "int"]
        assert [s.name for s in own] == ["block[0]", "block[2]", "x"]
        again = run_scan(slicer, handle, spec, own)  # the element's own spec, as plot_jobs gives
    assert {r.fields for r in requests} == {("block", "x")}
    expected = [np.ascontiguousarray(v) for v in (rec["block"][:, 0], rec["block"][:, 2], rec["x"])]
    for i, values in enumerate(expected):
        for level, got in assemble(run, i, n, values.dtype).items():
            assert orc.compare_records(records(got), orc.reduceat_level(values, level)) == [], (
                i,
                level,
            )
        check_stats(run.result.stats[i], values)
        check_stats(again.result.stats[i], values)
    assert run.result.monotonic == "increasing"


def test_element_refs_in_range_and_coarse_and_their_errors(tmp_path: Path, slicer: Slicer) -> None:
    """Range M4 and the coarse preview read ``[..., element]``; ``column_of_ref`` refuses an
    element beyond the array, an element of an array of compounds, and ``ref_values`` takes
    the element after the member lookup (also of a record fill value)."""
    n = 50_000
    rec = np.zeros(n, dtype=[("block", "<i4", (2,)), ("pairs", [("a", "<i4")], (2,))])
    rec["block"][:, 1] = np.arange(n) % 997
    rec["block"][:, 0] = -1
    path = tmp_path / "e.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("t", data=rec, chunks=(8_192,))
    ref = ColumnRef("/t", ("block",), element=1)
    values = np.ascontiguousarray(rec["block"][:, 1])
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/t")
        spec_e = ps.column_of_ref(ref, cols)
        axis = pa.axis_for(spec_e, d.Selector.VALUE)
        grid = d.PixelGrid(58.0, 1141.0)
        rspec = RangeSpec(VIEW, 1, 1, "/t", (ref,), None, 0.0, float(n), 0, n, grid)
        got, points = run_range(slicer, handle, rspec, cols, [axis])
        edges = d.pixel_edges(0.0, float(n), grid, n)
        assert orc.compare_records(got[0], as_records(orc.brute_m4(values, 0, edges))) == []
        assert np.array_equal(points[0].values, values[points[0].rows])
        coarse = ps.plan_coarse(
            slicer, handle, CoarseRequest(VIEW, 1, 1, (ref,), n, 1e9), columns=[cols], fills=[None]
        )
        try:
            while (span := ps.coarse_step(coarse, slicer, handle)) is not None:
                if span.constant:
                    continue
                e = d.even_edges(span.r0, span.r1, min(span.r1 - span.r0, ps.COARSE_SPAN_BUCKETS))
                want = orc.brute_m4(values[span.r0 : span.r1], span.r0, e)
                assert orc.compare_records(span.records[0], want) == []
        finally:
            ps.close_coarse(coarse)
        with pytest.raises(ValueError, match="no column spec"):
            ps.column_of_ref(ColumnRef("/t", ("nope",), element=0), cols)
        with pytest.raises(ValueError, match="outside"):
            ps.column_of_ref(ColumnRef("/t", ("block",), element=2), cols)
        pairs = next(s for s in cols if s.member_path == ("pairs",))
        if pairs.kind == "array":
            with pytest.raises(ValueError, match="is not a value"):
                ps.column_of_ref(ColumnRef("/t", ("pairs",), element=0), cols)
    fill = np.zeros((), dtype=rec.dtype)
    fill["block"] = (7, 9)
    assert int(ps.ref_values(fill, ref)) == 9
    assert ps.ref_values(rec, ref).tolist() == values.tolist()
    assert ps.ref_values(rec["block"], ColumnRef("/t", element=0)).tolist() == [-1] * n

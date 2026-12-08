"""Wave 2-0 gate cross tests (M4 contract 13 L-3, section 9): ``plot_scan`` with a real
``PyramidWriter`` as its sink against ``PlotCache`` (a scan writes, commits and reads back a
cache file whose levels equal brute force), and ``FakeWorker`` driving step handlers built on
``plot_scan`` (progress, cancel, a crash mid-scan, ``WORKER_RESTARTED``, an injected
``FileChangedError``, ``M4_RANGE`` between scan steps).

The agents of wave 2-0 could not import each other's modules (rule 43), so this file is where
``plot_scan``, ``pyramidfile``, ``plot_cache`` and the fake worker's step jobs meet. The
handlers below follow the worker rules of contract 4.2.6 (``tests/fakes/plot_steps.py`` is
W2-A's, in wave 2).
"""

from __future__ import annotations

import itertools
import os
import time
from collections.abc import Generator, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, cast

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tests.fakes.worker import WORKER_CRASHED, WORKER_RESTARTED, FakeWorker, StepJob
from tinyh5.core import decimate as d
from tinyh5.core import pyramidfile
from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.filehandle import FileHandle, FileKey, open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.pyramidfile import PyramidReader, PyramidWriter
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes as pa
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import ColumnSpec, column_specs, convention_names
from tinyh5.services.plot_cache import CacheKey, PlotCache
from tinyh5.services.plot_types import (
    ColumnRef,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    ViewResult,
)
from tinyh5.services.requests import Priority
from tinyh5.services.worker_protocol import WOp, WProgress, WReply, WRequest

type Array = NDArray[Any]

VIEW: Final = ("plot", 0)
#: ``/series_1e9``'s formula (M4_WAVE_1-0 section 1; the manifest's ``formula``).
SAW_PERIOD: Final = 65_536
SAW_OFFSET: Final = 32_768
SPIKES: Final = ((1_000_003, 7, 1e6), (999_983, 11, -1e6))
#: The tmp column with fill runs: 4 Mi rows in chunks of 2**16 rows, a few chunks written.
SPARSE_N: Final = 1 << 22
SPARSE_CHUNK: Final = 1 << 16
SPARSE_WRITTEN: Final = (0, 1, 5, 17, 18, 40, 63)


def series_values(r0: int, r1: int) -> NDArray[np.float64]:
    rows = np.arange(r0, r1, dtype=np.int64)
    values = (rows % SAW_PERIOD).astype(np.float64) - float(SAW_OFFSET)
    for modulus, remainder, value in SPIKES:
        values[rows % modulus == remainder] = value
    return values


def specs_of(handle: FileHandle, slicer: Slicer, path: str) -> tuple[ColumnSpec, ...]:
    """The column specs of a dataset as the grid builds them (its conventions read)."""
    info = slicer.info(handle, path)
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    values = {a.name: a.value for a in attrs if a.name in wanted and not a.truncated}
    return column_specs(info, values, {})


def direct(path: Path | str, name: str) -> Array:
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        out: Array = np.asarray(f[name][()])
        return out


def scan_spec(path: str, ref: ColumnRef, n: int, **kw: Any) -> ScanSpec:
    fields: dict[str, Any] = {
        "view": VIEW,
        "gen": 1,
        "scan_id": 11,
        "path": path,
        "refs": (ref,),
        "roles": ("y",),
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


def cache_key(path: Path, slicer: Slicer, handle: FileHandle, ref: ColumnRef) -> CacheKey:
    """The key ``job_plot_open`` builds (3.9): the file's identity, the dataset, the column and
    the aggregation dtype (``plot_axes.agg_dtype_for``)."""
    fk = FileKey.from_path(path)
    info = slicer.info(handle, ref.path)
    spec = specs_of(handle, slicer, ref.path)[0]
    dtype = pa.agg_dtype_for(spec, ref.part)
    return CacheKey(
        fk.path, fk.size, fk.mtime_ns, ref.path, ref.cache_column(), str(dtype), info.shape or ()
    )


def file_levels(path: Path, key: CacheKey) -> tuple[PyramidReader, dict[int, d.BucketRecords]]:
    """Every level of a committed cache file, read whole through ``PyramidReader``."""
    reader = PyramidReader(str(path))
    out: dict[int, d.BucketRecords] = {}
    for entry in reader.header.levels:
        level = reader.read_level(entry.level, 0, entry.count)
        out[entry.level] = level.records(level.j0, level.j0 + level.count)
    assert CacheKey.from_json(reader.header.key) == key
    return reader, out


def scan_into_cache(
    slicer: Slicer,
    handle: FileHandle,
    spec: ScanSpec,
    columns: Sequence[ColumnSpec],
    *,
    cache: PlotCache,
    key: CacheKey,
) -> tuple[ScanResult, Path | None, int]:
    """What the worker does for a SCAN with ``file_levels`` (4.2.6): a ``PyramidWriter`` at
    ``temp_path`` is the scan's sink; at the end ``finish`` with ``sink_header`` and
    ``PlotCache.commit``; the writer is aborted unless committed."""
    tmp = cache.temp_path(key, os.getpid())
    writer = PyramidWriter(str(tmp), spec.n, np.dtype(key.dtype), spec.file_levels, key.as_json())
    committed: Path | None = None
    partials = 0
    state = ps.plan_scan(slicer, handle, spec, columns=columns, sink=writer)
    try:
        while True:
            more = ps.scan_step(state, slicer, handle, check=lambda: None)
            partials += ps.scan_partial(state, now=time.monotonic()) is not None
            if not more:
                break
        result = ps.scan_result(state)
        assert cache.can_store(writer.nbytes)
        writer.finish(*ps.sink_header(state))
        committed = cache.commit(Path(writer.path), key)
        result = replace(result, cache_path=None if committed is None else str(committed))
    finally:
        ps.close_scan(state)
        if committed is None:
            writer.abort()
    return result, committed, partials


def make_sparse(path: Path, dtype: str, fill: float | int) -> NDArray[Any]:
    """A chunked column with fill runs: only ``SPARSE_WRITTEN`` chunks are written; the float
    one holds NaN and ±Inf in its written chunks. Returns the values as stored."""
    rng = np.random.default_rng(20261112)
    values: NDArray[Any] = np.full(SPARSE_N, fill, dtype=dtype)
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "/col", shape=(SPARSE_N,), dtype=dtype, chunks=(SPARSE_CHUNK,), fillvalue=fill
        )
        for k in SPARSE_WRITTEN:
            r0 = k * SPARSE_CHUNK
            block: NDArray[Any]
            if dtype == "f8":
                block = np.cumsum(rng.normal(size=SPARSE_CHUNK))
                block[rng.integers(0, SPARSE_CHUNK, 50)] = np.nan
                block[rng.integers(0, SPARSE_CHUNK, 3)] = np.inf
                block[rng.integers(0, SPARSE_CHUNK, 3)] = -np.inf
            else:
                block = rng.integers(-(2**62), 2**62, SPARSE_CHUNK, dtype=np.int64)
            ds[r0 : r0 + SPARSE_CHUNK] = block
            values[r0 : r0 + SPARSE_CHUNK] = block
    return values


@pytest.fixture
def slicer() -> Iterator[Slicer]:
    s = Slicer(MemoryBudget(512 * MiB))
    yield s
    s.close()


# ------------------------------------------------------------------- PyramidWriter as the sink
@pytest.mark.parametrize(("dtype", "fill"), [("f8", 2.5), ("i8", -7)])
def test_a_scan_writes_commits_and_reads_back_a_cache_file(
    tmp_path: Path, slicer: Slicer, dtype: str, fill: float | int
) -> None:
    """A column with fill runs: every file level of the committed file equals the pyramid by
    ``fmin.reduceat`` over the stored values; the header holds the scan's exact statistics and
    sortedness; ``lookup`` finds the file and a second scan of a newer file version replaces
    it (same prefix)."""
    path = tmp_path / "sparse.h5"
    values = make_sparse(path, dtype, fill)
    cache = PlotCache(tmp_path / "cache" / "pyramids", 64 * MiB, min_free=0)
    ref = ColumnRef("/col")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/col")
        key = cache_key(path, slicer, handle, ref)
        spec = scan_spec("/col", ref, SPARSE_N, file_levels=(1, 2, 3), emit_from=1, ui_from=2)
        result, final, partials = scan_into_cache(slicer, handle, spec, cols, cache=cache, key=key)
    assert partials > 0
    assert final is not None
    assert result.cache_path == str(final)
    assert cache.lookup(key) == final
    assert slicer.budget.used(READ_SCRATCH) == 0
    reader, levels = file_levels(final, key)
    try:
        assert sorted(levels) == [1, 2, 3]
        for level, got in levels.items():
            assert orc.compare_records(got, orc.reduceat_level(values, level)) == [], level
        header = reader.header
        assert header.complete
        assert header.n == SPARSE_N
        assert np.dtype(header.dtype) == np.dtype(dtype)
        assert header.stats is not None
        assert st.ColumnStats.from_json(header.stats) == result.stats[0]
        want = orc.brute_counts(values)
        assert result.stats[0].n_finite == want["n_finite"]
        assert (result.stats[0].min, result.stats[0].max) == (want["min"], want["max"])
        mono = orc.brute_sortedness(values)
        assert header.monotonic == {"sorted": mono.sorted, "first_break_row": mono.first_break_row}
        # a part of a level, as job_plot_view reads it
        part = reader.read_level(2, 100, 300)
        got_part = part.records(part.j0, part.j0 + part.count)
        assert orc.compare_records(got_part, orc.reduceat_level(values, 2).take(100, 300)) == []
        # the levels served from the file equal the oracle's levels served alike
        file_lv = [reader.read_level(e.level, 0, e.count) for e in header.levels]
    finally:
        reader.close()
    edges = d.pixel_edges(0.0, float(SPARSE_N), d.PixelGrid(0.0, 1200.0), SPARSE_N)
    served = d.serve(file_lv, edges, max_records=d.SERVE_MAX_RECORDS)
    oracle_lv = [
        d.PyramidLevel.from_records(level, SPARSE_N, 0, orc_records(values, level))
        for level in (1, 2, 3)
    ]
    want_served = d.serve(oracle_lv, edges, max_records=d.SERVE_MAX_RECORDS)
    assert served.levels == want_served.levels
    assert orc.compare_records(served.records, want_served.records) == []
    # a newer version of the file: the same prefix, a new name; commit deletes the old file
    with h5py.File(path, "a") as f:
        f["/col"].attrs["touched"] = 1
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10**9))
    with open_file(path, slicer.budget) as handle:
        key2 = cache_key(path, slicer, handle, ref)
        assert key2.prefix() == key.prefix()
        assert key2.name() != key.name()
        _, final2, _ = scan_into_cache(slicer, handle, spec, cols, cache=cache, key=key2)
    assert final2 is not None
    assert not final.exists()
    assert cache.lookup(key) is None
    assert cache.size()[1] == 1
    assert not [p for p in final2.parent.iterdir() if ".tmp." in p.name]


def orc_records(values: Array, level: int) -> d.BucketRecords:
    br = orc.reduceat_level(values, level)
    return d.BucketRecords(*(np.asarray(getattr(br, name)) for name in orc.M4_FIELDS))


def series_reference(
    n: int, c: int, written: Sequence[int], level: int, fill_bits: np.float64
) -> orc.BruteRecords:
    """Level ``level`` of ``/series_1e9`` from its closed form: a bucket without a written row
    is a fill record; otherwise the extremes come from its written rows only (fill is NaN), so
    no bucket of 16 Mi rows is materialised."""
    written_set = set(written)
    edges = orc.level_edges(n, level).tolist()
    cols: dict[str, list[Any]] = {name: [] for name in orc.M4_FIELDS}

    def at(row: int) -> np.float64:
        return series_values(row, row + 1)[0] if row // c in written_set else fill_bits

    for a, b in itertools.pairwise(edges):
        segs = [
            (max(a, k * c), min(b, (k + 1) * c, n))
            for k in range(a // c, -(-b // c))
            if k in written_set
        ]
        if segs:
            vals = np.concatenate([series_values(lo, hi) for lo, hi in segs])
            rows = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in segs])
            vmin, vmax = vals.min(), vals.max()
            imin = int(rows[int(np.argmin(vals))])
            imax = int(rows[int(np.argmax(vals))])
            good = int(vals.shape[0])
        else:
            vmin = vmax = np.float64(np.nan)
            imin = imax = -1
            good = 0
        for name, value in (
            ("start", a), ("stop", b), ("vmin", vmin), ("vmax", vmax), ("first", at(a)),
            ("last", at(b - 1)), ("imin", imin), ("imax", imax), ("nbad", (b - a) - good),
        ):  # fmt: skip
            cols[name].append(value)
    ints = {"start", "stop", "imin", "imax", "nbad"}
    arrays: list[Any] = [
        np.array(cols[name], dtype=np.int64 if name in ints else np.float64)
        for name in orc.M4_FIELDS
    ]
    return orc.BruteRecords(*arrays)


def test_series_1e9_scan_writes_its_file_levels(
    fixtures: FixtureStore, slicer: Slicer, tmp_path: Path
) -> None:
    """``/series_1e9`` (10**9 rows, 16 written chunks; fill runs fed by arithmetic) scanned at
    ``emit_from=3`` with file levels 3-4: the committed file's levels equal the closed form,
    its header counts the finite rows of the written chunks and ``sorted='no'``."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c = int(record["shape"][0]), int(record["chunks"][0])
    written = [int(k) for k in record["written_chunks"]]
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        fill_bits = np.float64(f["/series_1e9"][4 * c])
    cache = PlotCache(tmp_path / "pyramids", 64 * MiB, min_free=0)
    ref = ColumnRef("/series_1e9")
    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/series_1e9")
        key = cache_key(path, slicer, handle, ref)
        spec = scan_spec("/series_1e9", ref, n, file_levels=(3, 4), emit_from=3, ui_from=3)
        result, final, _ = scan_into_cache(slicer, handle, spec, cols, cache=cache, key=key)
    assert final is not None
    reader, levels = file_levels(final, key)
    try:
        assert sorted(levels) == [3, 4]
        for level, got in levels.items():
            want = series_reference(n, c, written, level, fill_bits)
            assert orc.compare_records(got, want) == [], level
        header = reader.header
        finite = sum(min((k + 1) * c, n) - k * c for k in written)
        assert header.stats is not None
        assert header.stats["n_finite"] == finite == result.stats[0].n_finite
        assert header.monotonic is not None
        assert header.monotonic["sorted"] == "no"
    finally:
        reader.close()


def test_a_full_disk_aborts_the_writer_and_the_scan_goes_on(
    tmp_path: Path, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``ENOSPC`` from the writer's positioned write propagates out of ``scan_step``; the
    worker aborts the writer (no temporary is left) and the scan finishes without a sink with
    the same UI levels (3.9: a cache error never fails a plot)."""
    path = tmp_path / "sparse.h5"
    values = make_sparse(path, "f8", 2.5)
    cache = PlotCache(tmp_path / "pyramids", 64 * MiB, min_free=0)
    ref = ColumnRef("/col")
    # the writer's positioned write: os.pwrite, or os.write after an lseek where there is no
    # os.pwrite (Windows)
    call = "pwrite" if pyramidfile._HAS_PWRITE else "write"
    real_write = getattr(os, call)
    calls = {"n": 0}

    def full_disk(fd: int, data: Any, *offset: int) -> int:
        calls["n"] += 1
        if calls["n"] > 3:
            raise OSError(28, "No space left on device")
        return int(real_write(fd, data, *offset))

    with open_file(path, slicer.budget) as handle:
        cols = specs_of(handle, slicer, "/col")
        key = cache_key(path, slicer, handle, ref)
        spec = scan_spec("/col", ref, SPARSE_N, file_levels=(1, 2), emit_from=1, ui_from=2)
        writer = PyramidWriter(
            str(cache.temp_path(key, os.getpid())), SPARSE_N, np.dtype("f8"), (1, 2), key.as_json()
        )
        monkeypatch.setattr(os, call, full_disk)
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=writer)
        failures = 0
        deltas: list[tuple[d.PyramidLevel, ...]] = []
        try:
            while True:
                try:
                    more = ps.scan_step(state, slicer, handle, check=lambda: None)
                except OSError:
                    failures += 1
                    writer.abort()
                    ps.detach_sink(state)
                    continue
                p = ps.scan_partial(state, now=time.monotonic())
                if p is not None:
                    deltas.append(p.deltas[0])
                if not more:
                    break
            result = ps.scan_result(state)
        finally:
            ps.close_scan(state)
            writer.abort()
    monkeypatch.undo()
    assert failures == 1
    assert not Path(writer.path).exists()
    assert cache.size() == (0, 0)
    deltas.append(result.deltas[0])
    buffers: dict[int, d.LevelBuffer] = {}
    for group in deltas:
        for delta in group:
            buffers.setdefault(delta.level, d.LevelBuffer(delta.level, SPARSE_N, np.dtype("f8")))
            buffers[delta.level].append(delta)
    assert sorted(buffers) == list(range(2, d.top_level(SPARSE_N) + 1))
    for level, buf in buffers.items():
        view = buf.view()
        got = view.records(view.j0, view.j0 + view.count)
        assert orc.compare_records(got, orc.reduceat_level(values, level)) == [], level


# ------------------------------------------------------------------- FakeWorker step handlers
def scan_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """A SCAN handler on ``plot_scan`` as contract 4.2.6 describes ``worker_main``'s: the
    child's Slicer and file handle, ``check()`` before every read, a ``PyramidWriter`` sink at
    ``temp_path(key, pid)`` when the spec carries a cache, ``finish`` + ``commit`` at the end,
    a sink ``OSError`` aborting the writer only, and a ``finally`` that closes the scan and
    aborts an uncommitted writer."""
    spec = request.spec
    assert isinstance(spec, ScanSpec)
    slicer = job.slicer
    handle = job.handle()
    columns = specs_of(handle, slicer, spec.path)
    cache: PlotCache | None = None
    key: CacheKey | None = None
    writer: PyramidWriter | None = None
    if spec.file_levels and spec.cache_dir is not None and spec.cache_key is not None:
        cache = PlotCache(Path(spec.cache_dir), spec.cache_cap, min_free=spec.cache_min_free)
        key = CacheKey.from_json(spec.cache_key)
        tmp = cache.temp_path(key, job.pid)
        writer = PyramidWriter(
            str(tmp), spec.n, np.dtype(key.dtype), spec.file_levels, key.as_json()
        )
    WRITERS[request.rid] = writer
    committed: Path | None = None
    state = ps.plan_scan(slicer, handle, spec, columns=columns, sink=writer)
    started = time.monotonic()
    try:
        while True:
            try:
                more = ps.scan_step(state, slicer, job.handle(), check=job.check)
            except OSError:
                if writer is None:
                    raise
                writer.abort()
                writer = None
                ps.detach_sink(state)
                continue
            yield ps.scan_partial(state, now=time.monotonic())
            if not more:
                break
        result = ps.scan_result(state)
        if (
            writer is not None
            and cache is not None
            and key is not None
            and time.monotonic() - started >= spec.min_cache_s
            and cache.can_store(writer.nbytes)
        ):
            writer.finish(*ps.sink_header(state))
            committed = cache.commit(Path(writer.path), key)
        return replace(result, cache_path=None if committed is None else str(committed))
    finally:
        ps.close_scan(state)
        if writer is not None and committed is None:
            writer.abort()


#: The writer each SCAN request made (tests check that its temporary is gone).
WRITERS: dict[int, PyramidWriter | None] = {}


def range_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """An M4_RANGE handler on ``plot_scan``: the reply is a ``ViewResult`` (served, exact,
    level 0)."""
    spec = request.spec
    assert isinstance(spec, RangeSpec)
    slicer = job.slicer
    handle = job.handle()
    columns = specs_of(handle, slicer, spec.path)
    axes = [pa.axis_for(columns[0], ref.part) for ref in spec.refs]
    state = ps.plan_range(slicer, handle, spec, columns=columns, axes=axes)
    try:
        while ps.range_step(state, slicer, job.handle(), check=job.check):
            yield None
        points = ps.range_points(state)
        return ViewResult(
            spec.view, spec.gen, spec.seq, spec.x0, spec.x1, spec.i0, spec.i1, spec.grid,
            True, True, 0, points, 0,
        )  # fmt: skip
    finally:
        ps.close_range(state)


def file_key_of(path: Path) -> tuple[int, int, int, int]:
    k = FileKey.from_path(path)
    return (k.size, k.mtime_ns, k.inode, k.dev)


class Harness:
    """A FakeWorker with the plot_scan handlers and a tmp column with fill runs."""

    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "sparse.h5"
        self.values = make_sparse(self.path, "f8", 2.5)
        self.cache_dir = tmp_path / "pyramids"
        self.worker = FakeWorker(
            MemoryBudget(256 * MiB),
            step_jobs={WOp.SCAN: scan_handler, WOp.M4_RANGE: range_handler},
        )
        self.replies: list[WReply] = []
        self.progress: list[WProgress] = []
        self.ref = ColumnRef("/col")
        s = Slicer(MemoryBudget(64 * MiB))
        try:
            with open_file(self.path, s.budget) as handle:
                self.key = cache_key(self.path, s, handle, self.ref)
        finally:
            s.close()

    def spec(self, **kw: Any) -> ScanSpec:
        fields: dict[str, Any] = {
            "file_levels": (1, 2),
            "emit_from": 1,
            "ui_from": 2,
            "cache_dir": str(self.cache_dir),
            "cache_cap": 64 * MiB,
            "cache_min_free": 0,
            "cache_key": self.key.as_json(),
        }
        fields.update(kw)
        return scan_spec("/col", self.ref, SPARSE_N, **fields)

    def submit(self, spec: object, op: WOp = WOp.SCAN, **kw: Any) -> int:
        return self.worker.submit(
            op, file_path=str(self.path), file_key=file_key_of(self.path), spec=spec,
            on_reply=self.replies.append, on_progress=self.progress.append, **kw,
        )  # fmt: skip

    def temporaries(self) -> list[Path]:
        if not self.cache_dir.exists():
            return []
        return [p for p in self.cache_dir.iterdir() if ".tmp." in p.name]

    def scratch_used(self) -> int:
        return self.worker.budget.used(READ_SCRATCH)


@pytest.fixture
def harness(tmp_path: Path, qapp: Any) -> Iterator[Harness]:
    h = Harness(tmp_path)
    yield h
    h.worker.close()


def test_fake_worker_runs_a_plot_scan_into_the_cache(harness: Harness) -> None:
    """Each step's ``ScanPartial`` arrives as ``WProgress``; the deltas of every progress value
    plus the reply's rebuild the UI levels; the reply's cache file holds the file levels; the
    worker's scratch is free afterwards."""
    h = harness
    rid = h.submit(h.spec(), priority=Priority.METADATA)
    h.worker.run_pending(max_jobs=1)
    assert h.replies == []
    assert len(h.progress) == 1
    assert h.scratch_used() > 0  # the scan's reservation lives while the job does
    h.worker.run_pending()
    (reply,) = h.replies
    assert reply.ok, reply.error
    assert reply.rid == rid
    result = cast("ScanResult", reply.value)
    assert all(isinstance(p.value, ScanPartial) for p in h.progress)
    partials = [cast("ScanPartial", p.value) for p in h.progress]
    assert all(p.scan_id == 11 for p in partials)
    rows = [p.rows_done for p in partials]
    assert rows == sorted(rows)
    assert rows[-1] == SPARSE_N
    assert result.rows_done == SPARSE_N
    buffers: dict[int, d.LevelBuffer] = {}
    for deltas in [p.deltas[0] for p in partials] + [result.deltas[0]]:
        for delta in deltas:
            buffers.setdefault(delta.level, d.LevelBuffer(delta.level, SPARSE_N, np.dtype("f8")))
            buffers[delta.level].append(delta)
    assert sorted(buffers) == list(range(2, d.top_level(SPARSE_N) + 1))
    for level, buf in buffers.items():
        view = buf.view()
        got = view.records(view.j0, view.j0 + view.count)
        assert orc.compare_records(got, orc.reduceat_level(h.values, level)) == [], level
    assert result.cache_path is not None
    final = Path(result.cache_path)
    assert final.parent == h.cache_dir
    reader, levels = file_levels(final, h.key)
    reader.close()
    for level in (1, 2):
        assert orc.compare_records(levels[level], orc.reduceat_level(h.values, level)) == []
    assert h.temporaries() == []
    assert h.scratch_used() == 0


def test_cancel_between_steps_closes_the_scan_and_its_writer(harness: Harness) -> None:
    h = harness
    rid = h.submit(h.spec())
    h.worker.run_pending(max_jobs=2)
    writer = WRITERS[rid]
    assert writer is not None
    assert Path(writer.path).exists()
    assert h.scratch_used() > 0
    h.worker.cancel(rid)
    assert not Path(writer.path).exists()
    assert h.scratch_used() == 0
    assert h.worker.run_pending() == 0
    assert h.replies == []
    assert len(h.progress) == 2


def test_a_crash_mid_scan_fails_the_job_and_frees_it(harness: Harness) -> None:
    """``crash_on(after_steps=2)``: two progress values arrive, then ``WorkerCrashed``; the
    generator's ``finally`` closes the scan and aborts the writer. A real crash cannot run the
    ``finally``: ``cleanup_temps(pid=old)`` removes what the dead process left (3.7)."""
    h = harness
    h.worker.crash_on(WOp.SCAN, after_steps=2)
    old_pid = h.worker.pid
    rid = h.submit(h.spec())
    writer = None
    while not h.replies:
        assert h.worker.run_pending(max_jobs=1) == 1
        writer = writer or WRITERS.get(rid)
    (reply,) = h.replies
    assert not reply.ok
    assert reply.error == WORKER_CRASHED
    assert len(h.progress) == 2
    assert writer is not None
    assert not Path(writer.path).exists()
    assert h.scratch_used() == 0
    assert h.worker.pid != old_pid
    # what a killed process leaves behind: its temporary, removed by pid
    assert old_pid is not None
    cache = PlotCache(h.cache_dir, 64 * MiB, min_free=0)
    left = cache.temp_path(h.key, old_pid)
    left.write_bytes(b"\0" * 4096)
    assert cache.cleanup_temps(pid=old_pid) == 4096  # bytes freed, as clear()
    assert not left.exists()


def test_a_restart_answers_worker_restarted_and_never_reruns(harness: Harness) -> None:
    h = harness
    rid = h.submit(h.spec())
    h.worker.run_pending(max_jobs=1)
    writer = WRITERS[rid]
    assert writer is not None
    h.worker.restart()
    (reply,) = h.replies
    assert reply.rid == rid
    assert reply.error == WORKER_RESTARTED
    assert not Path(writer.path).exists()
    assert h.scratch_used() == 0
    assert h.worker.run_pending() == 0
    assert h.worker.steps_done(rid) == 0
    # the service resubmits once with a new scan id: it runs to the end in the new process
    rid2 = h.submit(h.spec(scan_id=12))
    h.worker.run_pending()
    assert h.replies[-1].rid == rid2
    assert h.replies[-1].ok
    assert cast("ScanResult", h.replies[-1].value).scan_id == 12
    assert h.temporaries() == []


def test_a_changed_file_fails_the_scan_mid_way(harness: Harness) -> None:
    h = harness
    h.worker.fail(WOp.SCAN, FileChangedError(str(h.path)), after_steps=1)
    rid = h.submit(h.spec())
    h.worker.run_pending()
    (reply,) = h.replies
    assert reply.rid == rid
    assert not reply.ok
    assert reply.error is not None
    assert reply.error.kind == "FileChangedError"
    assert len(h.progress) == 1
    assert h.temporaries() == []
    assert h.scratch_used() == 0


def test_a_view_refinement_runs_between_scan_steps(harness: Harness) -> None:
    """A VISIBLE ``M4_RANGE`` submitted while a METADATA scan runs is served before the
    scan's next step, and its points equal brute force over the stored values."""
    h = harness
    scan_rid = h.submit(h.spec(), priority=Priority.METADATA)
    h.worker.run_pending(max_jobs=1)
    grid = d.PixelGrid(0.0, 800.0)
    i0, i1 = 1_000, 3_000_000
    rspec = RangeSpec(VIEW, 1, 5, "/col", (h.ref,), None, float(i0), float(i1), i0, i1, grid)
    range_rid = h.submit(rspec, op=WOp.M4_RANGE, priority=Priority.VISIBLE)
    while not any(r.rid == range_rid for r in h.replies):
        h.worker.run_pending(max_jobs=1)
    assert not any(r.rid == scan_rid for r in h.replies)
    first_range = h.worker.steps_run.index(range_rid)
    assert h.worker.steps_run[:first_range] == [scan_rid]
    assert set(h.worker.steps_run[first_range:]) == {range_rid}
    reply = next(r for r in h.replies if r.rid == range_rid)
    assert reply.ok, reply.error
    view = cast("ViewResult", reply.value)
    assert (view.served, view.exact, view.level) == (True, True, 0)
    edges = d.pixel_edges(float(i0), float(i1), grid, SPARSE_N)
    want = orc.brute_m4(h.values, 0, edges)
    expected = d.line_points(d.BucketRecords(*(getattr(want, f) for f in orc.M4_FIELDS)))
    (points,) = view.points
    assert np.array_equal(points.rows, expected.rows)
    assert np.array_equal(points.y, expected.y, equal_nan=True)
    h.worker.run_pending()
    assert h.replies[-1].rid == scan_rid
    assert h.replies[-1].ok
    assert h.scratch_used() == 0

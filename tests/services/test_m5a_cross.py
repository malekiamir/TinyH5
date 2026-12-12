"""Milestone 5a gate cross tests (contract 9, "Gate duties"), across modules written by
different agents of one wave (each agent tested its own side alone, rule 62).

After wave 1:

* (b) ``export_jobs.plan_export`` with the real ``Slicer.plane_tiles`` (W1-A) as its
  ``TileMap`` (W1-B's local Protocol): ``/sparse`` rows 0..2,048, as stored and transposed,
  NPY and CSV, writes the bytes ``tiles=None`` writes and decodes only written chunks; the
  real tiles list exactly what h5py's chunk index lists, without a guarded read.
* (d) ``StatsService`` (W1-C) on the worker route (``FakeWorker`` running ``plot_steps``) over
  every numeric field of big_table equals the ``core.stats`` oracle, and so does the repeat
  served from the cache file that scan wrote.
* The settings' export format names (W1-D) are the export's (W1-B).

(a) is ``test_export_jobs.test_csv_of_every_zoo_dataset_equals_copy`` (it compares with the
refactored ``job_grid_copy``); (c) is ``test_image_types.test_golden_table_over_every_ci_fixture``
(the real ``inspect_node`` and ``class_name``) with R14 in ``test_architecture``; (e) is in
``tests/ui/test_m5a_cross_ui.py``; (f) is ``test_error_presenter``'s 5a context tests."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast, get_args

import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.fakes import plot_steps
from tests.fakes.worker import FakeWorker
from tests.services.test_export_jobs import Rig as ExportRig
from tests.services.test_export_jobs import (
    chunks_of_read,
    copy_rows,
    h5_values,
    read_csv,
    run,
    sha,
    spec_for,
    written_chunks,
)
from tests.services.test_stats_service import FakeStatProbe, _record, assert_stats, table_oracle
from tests.services.test_stats_service import Rig as StatsRig
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.slicer import PlaneTiles, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import export_jobs as ej
from tinyh5.services import export_types, settings
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_types import ColumnRef, ScanSpec
from tinyh5.services.ports import WorkerPort
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import STATS_VIEW, StatsRequest
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


# ---------------------------------------------------------------------- (b) plane_tiles x export
@pytest.fixture
def export_rig(budget: MemoryBudget, tmp_path: Path) -> Iterator[ExportRig]:
    out = ExportRig(budget, tmp_path, IoContext(budget), Slicer(budget))
    try:
        yield out
    finally:
        out.ctx.close_all()
        out.slicer.close()
        for handle in out.handles.values():
            handle.close()
    assert budget.used() == 0


def test_real_plane_tiles_list_what_h5py_lists(
    fixtures: FixtureStore, export_rig: ExportRig
) -> None:
    """``plane_tiles`` of ``/sparse`` (dims (0, 1) and (1, 0)) is the manifest's written chunks,
    read from metadata only, and it is a ``TileMap`` to the export (mypy checks the
    assignment)."""
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    handle = export_rig.handle(sparse)
    written = written_chunks(sparse, "/sparse")
    guard.reset_read_counts()
    tiles = export_rig.slicer.plane_tiles(handle, "/sparse", dims=(0, 1), index=(0, 0))
    swapped = export_rig.slicer.plane_tiles(handle, "/sparse", dims=(1, 0), index=(0, 0))
    assert sum(guard.read_counts().values()) == 0
    assert isinstance(tiles, PlaneTiles)
    assert isinstance(swapped, PlaneTiles)
    as_map: ej.TileMap = tiles  # the frozen record satisfies the Protocol's read-only members
    assert (as_map.tile_rows, as_map.tile_cols, as_map.chunk_bytes) == (1024, 1024, 8 * MiB)
    assert float(cast(Any, as_map.fill)) == -1.0
    assert tiles.written is not None
    assert swapped.written is not None
    assert {tuple(t) for t in tiles.written.tolist()} == written
    assert {(c, r) for r, c in swapped.written.tolist()} == written
    assert len(written) == 12
    box = {tuple(t) for t in tiles.tiles_in(0, 2048, 0, 131_372).tolist()}
    assert box == {t for t in written if t[0] < 2}


#: (fmt, rows, column runs of the plane): the NPY spans chunk column 127 (never written in chunk
#: rows 0-1, a fill group) and the last, partial chunk column; the CSV (98,304 cells, within
#: Copy's 100,000) crosses the chunk row at 1,024 and chunk columns 0, 1 and 128, written and
#: unwritten.
SPARSE_CASES: tuple[tuple[str, tuple[int, int], tuple[tuple[int, int], ...]], ...] = (
    ("npy", (0, 2048), ((0, 2048), (130_048, 1324))),
    ("csv", (0, 2048), ((1000, 40), (131_300, 8))),
)


@pytest.mark.parametrize("swap", [False, True], ids=["stored", "transposed"])
@pytest.mark.parametrize("case", SPARSE_CASES, ids=["npy", "csv"])
def test_export_with_real_plane_tiles_equals_tiles_none(
    fixtures: FixtureStore,
    export_rig: ExportRig,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, tuple[int, int], tuple[tuple[int, int], ...]],
    swap: bool,
) -> None:
    """Gate 1 (b): ``/sparse`` rows 0..2,048 with the real ``plane_tiles`` of the grid's plane
    (dims ``(row_dim, col_dim)``, as the worker will pass them) give the bytes of
    ``tiles=None``, decode only written chunks (the plan's estimate is exactly what was read),
    and ``tiles=None`` decodes unwritten chunks too."""
    fmt, rows, runs = case
    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    opened = export_rig.grid(sparse, "/sparse")
    shape, chunks = opened.info.shape, opened.info.chunks
    assert shape is not None
    assert chunks is not None
    ss = opened.spec.swapped() if swap else opened.spec
    assert ss.col_dim is not None
    handle = export_rig.handle(sparse)  # transposed: rows are columns 0..2,048 of /sparse
    tiles = export_rig.slicer.plane_tiles(
        handle, "/sparse", dims=(ss.row_dim, ss.col_dim), index=ss.index
    )
    assert isinstance(tiles, PlaneTiles)
    written = written_chunks(sparse, "/sparse")
    out = export_rig.tmp / f"sparse.{fmt}"
    spec = spec_for(opened, out, rows=rows, runs=runs, fmt=fmt, slice_spec=ss)
    export_rig.spy(monkeypatch)
    state, done = run(export_rig, sparse, spec, tiles=tiles)
    listed = sha(out)
    assert done.nbytes == out.stat().st_size
    decoded = [c for r in export_rig.reads for c in chunks_of_read(r, shape, chunks)]
    assert decoded
    assert set(decoded) <= written, set(decoded) - written
    # a band holds at most max(8 MiB, one chunk) of values (3.6 #3): a wide band is cut below
    # the chunk row and decodes its chunks once per band, exactly as the plan estimated
    assert len(decoded) * state.chunk_bytes == state.decode_bytes
    bands = len(decoded) // len(set(decoded))
    assert len(decoded) == bands * len(set(decoded))
    if fmt == "csv":
        assert bands == 1  # 48 columns: one band per chunk row
    if fmt == "npy":
        loaded = np.load(out, mmap_mode="r")
        n = sum(k for _, k in runs)
        assert loaded.shape == (rows[1] - rows[0], n)
        corner = np.asarray(h5_values(sparse, "/sparse", np.s_[0:5, 0:5]))
        np.testing.assert_array_equal(loaded[:5, :5], corner.T if swap else corner)
        assert loaded[1500, 100] == -1.0  # chunk (1, 0) or (0, 1): never written
        del loaded
    else:
        assert read_csv(out) == copy_rows(export_rig, sparse, opened, spec)
    out.unlink()
    export_rig.reads.clear()
    _, plain = run(export_rig, sparse, spec, tiles=None)
    assert plain.nbytes == done.nbytes
    assert sha(out) == listed
    everything = {c for r in export_rig.reads for c in chunks_of_read(r, shape, chunks)}
    assert everything - written  # tiles=None reads unwritten chunks too
    out.unlink()


# ---------------------------------------------------------------------- (d) stats on the worker
BIG_TABLE_NUMERIC = ("id", "value", "flag", "kind", "ts")


@pytest.fixture
def worker_stats(
    qapp: Any, budget: MemoryBudget, tmp_path: Path
) -> Iterator[Callable[[], StatsRig]]:
    """``StatsService`` whose every scan goes to a ``FakeWorker`` running ``plot_steps``
    (``io_scan_max_bytes=0``), with a pyramid cache under ``tmp_path``."""
    del qapp
    made: list[StatsRig] = []

    def factory() -> StatsRig:
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context() -> IoContext:
            ctx = IoContext(budget, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0
            return ctx

        io = IoService(context, mode="manual", check_payloads=True)
        worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=plot_steps.handlers())
        tasks = TaskRegistry()
        browse = BrowseService(
            io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
        )
        stats = StatsService(
            io,
            cast(WorkerPort, worker),
            browse,
            tasks,
            budget,
            Settings(tmp_path / f"settings{len(made)}.ini"),
            io_scan_max_bytes=0,
            min_cache_s=0.0,
            partial_ms=0.0,
        )
        rig = StatsRig(stats, browse, io, worker, tasks, budget, root)
        stats.updated.connect(functools.partial(_record, rig.events))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.stats.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
    for rig in made:
        assert rig.budget.used() == 0, rig.budget.snapshot()
        rig.stats.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


def test_worker_statistics_of_big_table_equal_the_oracle(
    worker_stats: Callable[[], StatsRig], fixtures: FixtureStore
) -> None:
    """Gate 1 (d): the five numeric fields of big_table in one request: one worker ``SCAN``
    (``plot_steps`` on the fake child), partials, then exact statistics equal to ``core.stats``
    over the stored values; the repeat answers the first scanned column from the cache file
    that scan wrote (exact at once) and rescans the others, again equal to the oracle."""
    rig = worker_stats()
    big_table = fixtures.path("big_table", "big_table.h5")
    fid = rig.open_file(big_table)
    refs = tuple(ColumnRef("/table", (name,)) for name in BIG_TABLE_NUMERIC)
    oracle = table_oracle(big_table, *BIG_TABLE_NUMERIC)

    def ask() -> StatsRequest:
        gen = rig.stats.bump(STATS_VIEW)
        req = StatsRequest(STATS_VIEW, gen, fid, refs, tuple(r.label() for r in refs))
        rig.stats.request(req)
        rig.run()
        return req

    first = ask()
    scans = rig.scans()
    assert len(scans) == 1
    assert not any(label.startswith("stats scan") for label in rig.labels())  # no I/O scan
    updates = rig.of(first.gen)
    assert any(c.phase == "scanning" for u in updates for c in u.columns)
    final = updates[-1]
    assert [c.phase for c in final.columns] == ["exact"] * len(refs)
    for col, name in zip(final.columns, BIG_TABLE_NUMERIC, strict=True):
        assert_stats(col.stats, oracle[name])
        assert col.rows_done == col.rows_total == 262_144
    assert final.columns[-1].axis is not None
    assert final.columns[-1].axis.kind == "time"
    assert any(r.op == WOp.CONVENTIONS for r in rig.worker.requests)

    again = ask()
    scans = rig.scans()
    assert len(scans) == 2
    rescan = scans[1].spec
    assert isinstance(rescan, ScanSpec)
    assert rescan.refs == refs[1:]  # the first scanned column came from its cache file
    repeat = rig.of(again.gen)
    assert all(u.columns[0].phase in ("queued", "exact") for u in repeat)
    for col, name in zip(repeat[-1].columns, BIG_TABLE_NUMERIC, strict=True):
        assert col.phase == "exact"
        assert_stats(col.stats, oracle[name])
    assert len(rig.tasks) == 0


# ---------------------------------------------------------------------- settings x export types
def test_settings_export_formats_are_the_exports() -> None:
    """``Settings.export_format`` (W1-D's ``ExportFileFormat``) names exactly the formats of
    ``export_types.ExportFormat`` (W1-B), so a remembered format is always one the dialog can
    put in an ``ExportSpec``."""
    formats = get_args(cast(Any, export_types.ExportFormat).__value__)
    assert get_args(settings.ExportFileFormat) == formats == ("csv", "npy")

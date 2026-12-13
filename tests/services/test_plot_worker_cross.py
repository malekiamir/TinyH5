"""Wave-2 gate cross tests (contract 13 L-3) of W2-A's I/O-thread jobs and W2-B's worker: a time
series' origin and coordinates agree between ``job_plot_open``/``job_plot_view`` (the I/O
thread) and the worker's ``series_origin``/``M4_RANGE``, so the worker's exact refinement of a
time column lands exactly where the I/O thread's views drew it.

Cases: an int64 time column whose first chunks are unwritten (NaT fill) and whose first
written values are NaT; a column whose rows are all fill (a finite fill, and NaT); a float64
"seconds since" column with NaN rows first; big_table's ``ts`` (a time column once its
variable-length ``units`` convention is applied).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import cast

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.services.test_plot_jobs import (
    drain,
    open_file,
    plot_open,
    request,
    time_axis,
    view_request,
)
from tests.services.test_worker_main import Harness, _key, _run_until_answered
from tinyh5.core import decimate as dm
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import plot_jobs as pj
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_axes import axis_for
from tinyh5.services.plot_types import ColumnRef, RangeSpec, ViewResult
from tinyh5.services.worker_main import dataset_columns, series_origin
from tinyh5.services.worker_protocol import WOp

NAT = np.iinfo(np.int64).min
CHUNK = 1 << 16
N = 4 * CHUNK
VIEW = ("plot", 0)
#: Fixed-length, so the I/O thread reads it itself (a variable-length one waits for the worker,
#: the big_table case below).
UNITS = np.bytes_(b"seconds since 1970-01-01")


@pytest.fixture
def times(tmp_path: Path) -> Path:
    path = tmp_path / "times.h5"
    rng = np.random.default_rng(5)
    with h5py.File(path, "w") as f:
        a = f.create_dataset("/a", shape=(N,), dtype="i8", chunks=(CHUNK,), fillvalue=NAT)
        block = np.full(CHUNK, NAT, dtype=np.int64)
        block[100:] = 1_600_000_000 + np.cumsum(rng.integers(0, 50, CHUNK - 100))
        a[2 * CHUNK : 3 * CHUNK] = block  # chunks 0, 1 and 3 unwritten
        a.attrs["units"] = UNITS
        b = f.create_dataset("/b", shape=(N,), dtype="i8", chunks=(CHUNK,), fillvalue=42)
        b.attrs["units"] = UNITS
        c = f.create_dataset("/c", shape=(N,), dtype="i8", chunks=(CHUNK,), fillvalue=NAT)
        c.attrs["units"] = UNITS
        values = 1e9 + np.cumsum(rng.random(N))
        values[:777] = np.nan
        d = f.create_dataset("/d", data=values, chunks=(CHUNK,))
        d.attrs["units"] = UNITS
    return path


def worker_origin(path: Path, ref: ColumnRef) -> int | float | None:
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            columns = dataset_columns(slicer, handle, ref.path, budget)
            spec = (
                next(c for c in columns if c.member_path == ref.member)
                if ref.member
                else columns[0]
            )
            assert axis_for(spec, Selector.VALUE).kind == "time"
            return series_origin(slicer, handle, ref, spec)
    finally:
        slicer.close()
        assert budget.used(READ_SCRATCH) == 0


def worker_range(path: Path, ref: ColumnRef, grid: dm.PixelGrid, n: int) -> dm.LinePoints:
    h = Harness()
    try:
        spec = RangeSpec(VIEW, 1, 9, ref.path, (ref,), None, 0.0, float(n), 0, n, grid)
        req = h.request(WOp.M4_RANGE, path, file_key=_key(path), spec=spec)
        reply = _run_until_answered(h, req.rid)
    finally:
        h.loop.close_all()
    assert reply.ok, reply.error
    result = cast("ViewResult", reply.value)
    assert (result.served, result.exact, result.level) == (True, True, 0)
    (points,) = result.points
    return points


@pytest.mark.parametrize(
    ("name", "want"),
    [("/a", "first written finite"), ("/b", 42), ("/c", None), ("/d", "first finite")],
)
def test_the_origin_and_coordinates_agree_between_the_io_thread_and_the_worker(
    times: Path, name: str, want: object
) -> None:
    budget = MemoryBudget(512 * MiB)
    ctx = IoContext(budget)
    ref = ColumnRef(name)
    try:
        open_file(ctx, times)
        opened, _ = plot_open(ctx, request([ref]))
        info = opened.ys[0]
        assert info.reason is None
        assert info.axis.kind == "time"
        io_origin = info.axis.origin
        grid = dm.PixelGrid(58.0, 1141.0)
        req = view_request([ref], 0.0, float(N), i0=0, i1=N, grid=grid)
        view = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
    finally:
        ctx.close_all()
    assert budget.used() == 0, budget.snapshot()
    assert isinstance(view, ViewResult)
    assert view.exact
    origin = worker_origin(times, ref)
    if isinstance(want, str):  # the first finite stored value
        with h5py.File(times, "r") as f, guard.allow_direct_reads():
            stored = f[name][:]
        finite = stored[np.isfinite(stored)] if stored.dtype.kind == "f" else stored[stored != NAT]
        assert origin == finite[0].item()
    else:
        assert origin == want
    # an origin of None is placed at 0 by both sides
    assert (io_origin or 0) == (origin or 0)
    (io_points,) = view.points
    worker_points = worker_range(times, ref, grid, N)
    assert np.array_equal(io_points.rows, worker_points.rows)
    assert np.array_equal(io_points.y, worker_points.y, equal_nan=True)
    assert np.array_equal(io_points.x, worker_points.x, equal_nan=True)


def test_big_table_ts_agrees_once_its_units_convention_is_applied(
    fixtures: FixtureStore,
) -> None:
    """``ts``'s ``ts_units`` is variable-length: the worker builds its column specs with it (as
    the grid does), and ``job_plot_specs`` rebuilds the I/O thread's with the worker's text
    (``time_axis``); both then place the column at the same origin, and the worker's exact
    ``M4_RANGE`` equals the I/O thread's raw view."""
    path = fixtures.path("big_table", "big_table.h5")
    ref = ColumnRef("/table", ("ts",))
    origin = worker_origin(path, ref)
    budget = MemoryBudget(512 * MiB)
    ctx = IoContext(budget)
    try:
        open_file(ctx, path)
        axis, _ = time_axis(ctx, path)
        assert axis.origin == origin
        n = 262_144
        grid = dm.PixelGrid(0.0, 640.0)
        req = view_request([ref], 0.0, float(n), i0=0, i1=n, grid=grid)
        view = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
    finally:
        ctx.close_all()
    assert isinstance(view, ViewResult)
    assert view.exact
    (io_points,) = view.points
    worker_points = worker_range(path, ref, grid, n)
    assert np.array_equal(io_points.rows, worker_points.rows)
    assert np.array_equal(io_points.y, worker_points.y, equal_nan=True)
    assert np.isfinite(worker_points.y).any()

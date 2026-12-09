"""``services.image_jobs`` (Milestone 5a contract 4.2.3, 3.3, 3.4, 8.1.2 "test_image_jobs.py"):
the Image tab's I/O-thread jobs, run on the test thread exactly as the I/O thread runs them
(``job(ctx, token)``, continuations included) and through a manual ``IoService`` with payload
checks, on the ci fixtures and ``tmp_path`` files."""

from __future__ import annotations

import functools
import gc
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import (
    ChunkTooLargeError,
    FileChangedError,
    FilterUnavailableError,
    ObjectNotFoundError,
    SelectionError,
)
from tinyh5.core.imaging import OVERVIEW_MAX_PIXELS, BlockAccumulator, reduced_shape
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import image_jobs as ij
from tinyh5.services import image_scan as isc
from tinyh5.services.grid_jobs import describe_columns
from tinyh5.services.image_types import (
    ImageOpened,
    ImageRequest,
    ImageShape,
    OverviewDone,
    OverviewPart,
    OverviewSpec,
    PixelRequest,
    PixelValue,
    RegionRequest,
    RegionResult,
    image_shape,
)
from tinyh5.services.io_context import IoContext, job_open
from tinyh5.services.plot_jobs import (
    IO_SCAN_MAX_BYTES,
    RAW_VIEW_IO_MAX_BYTES,
    WORKER_RAW_MAX_BYTES,
    vds_missing_text,
)
from tinyh5.services.requests import Cancelled, CancelToken, Continue, Generations

VIEW = ("image", 0)
REGION_VIEW = ("image-region", 0)


# ------------------------------------------------------------------------------ helpers
def token() -> CancelToken:
    return CancelToken(Generations(), VIEW, 0)


@dataclass
class Drained:
    """Every delivery of one job (continuations included) and its slices."""

    values: list[object] = field(default_factory=list)
    slices: int = 0

    @property
    def final(self) -> object:
        return self.values[-1]

    @property
    def partials(self) -> list[object]:
        return self.values[:-1]


def drain(ctx: IoContext, job: Callable[..., object], tok: CancelToken | None = None) -> Drained:
    """Run ``job`` and its continuations as the I/O thread does; every value must be plain."""
    tok = tok if tok is not None else token()
    out = Drained()
    while True:
        value = job(ctx, tok)
        out.slices += 1
        if isinstance(value, Continue):
            if value.value is not None:
                assert_plain(value.value, max_items=None)
                out.values.append(value.value)
            job = value.next_job
            continue
        assert_plain(value, max_items=None)
        out.values.append(value)
        return out


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def ctx(budget: MemoryBudget) -> Iterator[IoContext]:
    context = IoContext(budget)
    yield context
    context.close_all()
    assert budget.used() == 0, budget.snapshot()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def huge_contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


def open_file(ctx: IoContext, path: Path | str, file_id: int = 1) -> None:
    job_open(ctx, token(), file_id=file_id, path=str(path))


def direct(path: Path | str, name: str, selection: Any = ()) -> Any:
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        return np.asarray(f[name][selection])


def shape_of(ctx: IoContext, file_id: int, path: str) -> tuple[ImageShape, tuple[int, ...]]:
    info = ctx.slicer.info(ctx.handle(file_id), path)
    shape = image_shape(info)
    assert isinstance(shape, ImageShape), shape
    return shape, tuple(0 for _ in info.shape or ())


def open_request(
    ctx: IoContext,
    path: str,
    *,
    file_id: int = 1,
    shape: ImageShape | None = None,
    index: tuple[int, ...] | None = None,
    allowance: int = 0,
) -> ImageRequest:
    derived, zero = shape_of(ctx, file_id, path) if shape is None else (shape, ())
    return ImageRequest(
        VIEW, 3, file_id, path, derived, index if index is not None else zero, Selector.ABS,
        OVERVIEW_MAX_PIXELS, allowance,
    )  # fmt: skip


def opened_of(ctx: IoContext, request: ImageRequest, **kw: Any) -> ImageOpened:
    value = ij.job_image_open(ctx, token(), request=request, **kw)
    assert isinstance(value, ImageOpened)
    assert_plain(value, max_items=None)
    return value


def spec_of(opened: ImageOpened, *, partial_ms: float = 0.0) -> OverviewSpec:
    return OverviewSpec(
        VIEW, opened.gen, 5, opened.path, opened.shape, opened.index, opened.part, opened.rows,
        opened.cols, opened.channels, opened.factors, partial_ms,
    )  # fmt: skip


def region(
    ctx: IoContext,
    path: str,
    box: tuple[int, int, int, int],
    k: tuple[int, int],
    *,
    file_id: int = 1,
    offset: int | float | None = None,
) -> RegionRequest:
    shape, index = shape_of(ctx, file_id, path)
    return RegionRequest(
        REGION_VIEW, 2, 9, file_id, path, shape, index, Selector.ABS, *box, *k, offset
    )


@dataclass
class Spy:
    reads: list[ReadRequest] = field(default_factory=list)
    plans: int = 0


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Spy:
    record = Spy()
    real_read, real_plan = Slicer.read, Slicer.plan

    def read(self: Slicer, handle: Any, request: ReadRequest) -> Any:
        record.reads.append(request)
        return real_read(self, handle, request)

    def plan(self: Slicer, handle: Any, request: ReadRequest) -> Any:
        record.plans += 1
        return real_plan(self, handle, request)

    monkeypatch.setattr(Slicer, "read", read)
    monkeypatch.setattr(Slicer, "plan", plan)
    return record


def guarded_calls() -> int:
    return sum(guard.read_counts().values())


# ------------------------------------------------------------------------------ constants
def test_constants_follow_the_contract() -> None:
    assert ij.IMAGE_IO_BUILD_MAX_BYTES == 48 * MiB == IO_SCAN_MAX_BYTES
    assert ij.IMAGE_IO_REGION_MAX_BYTES == 24 * MiB == RAW_VIEW_IO_MAX_BYTES
    assert ij.IMAGE_WORKER_REGION_MAX_BYTES == 256 * MiB == WORKER_RAW_MAX_BYTES
    assert ij.IMAGE_SLICE_MS == 20.0


# ------------------------------------------------------------------------------ open
def test_flow_constant_reads_nothing(huge_contig: Path, ctx: IoContext, spy: Spy) -> None:
    """``/contig_2d_400g`` (10^6 x 50,000 f8, never allocated, fill -2.0): flow constant, the
    complete overview and exact statistics by arithmetic, no read and no plan; 20:1 is
    stretched (factors 1,024 x 32: 977 x 1,563 pixels)."""
    open_file(ctx, huge_contig)
    before = guarded_calls()
    opened = opened_of(ctx, open_request(ctx, "/contig_2d_400g"))
    assert guarded_calls() == before
    assert spy.reads == []
    assert spy.plans == 0
    assert opened.flow == "constant"
    assert (opened.rows, opened.cols, opened.channels) == (1_000_000, 50_000, 0)
    assert opened.square is False
    assert opened.factors == (1024, 32)
    assert opened.decode_bytes == 0
    assert opened.tiles is not None
    assert opened.tiles.constant()
    assert opened.offset == -2.0
    assert opened.overview is not None
    assert opened.overview.shape == (977, 1563)
    assert opened.overview.dtype == np.float32
    assert bool(np.all(opened.overview == 0.0))
    stats = opened.stats
    assert stats is not None
    assert stats.exact
    assert (stats.n_finite, stats.min, stats.max, stats.std) == (5 * 10**10, -2.0, -2.0, 0.0)
    assert 0 < opened.nbytes < opened.overview.nbytes  # the overview is not counted
    assert opened.warnings == ()
    assert opened.axis.column is opened.column


def test_flows_io_build_and_worker_build(
    zoo: Path, huge_sparse: Path, ctx: IoContext, spy: Spy
) -> None:
    """``/images/large`` decodes 4 MiB: io_build; ``/sparse`` 96 MiB (> 48 MiB): worker_build;
    ``/grid_1e10x1e6`` worker_build and stretched. The open reads no value (a one-pixel plan
    only)."""
    open_file(ctx, zoo)
    open_file(ctx, huge_sparse, file_id=2)
    before = guarded_calls()
    large = opened_of(ctx, open_request(ctx, "/images/large"))
    assert (large.flow, large.decode_bytes, large.factors, large.square) == (
        "io_build",
        4 * MiB,
        (2, 2),
        True,
    )
    assert (large.overview, large.stats, large.offset) == (None, None, 0)
    small_cap = opened_of(ctx, open_request(ctx, "/images/large"), io_build_max_bytes=1 * MiB)
    assert small_cap.flow == "worker_build"
    sparse = opened_of(ctx, open_request(ctx, "/sparse", file_id=2))
    assert (sparse.flow, sparse.decode_bytes, sparse.factors) == (
        "worker_build",
        96 * MiB,
        (512, 512),
    )
    assert sparse.tiles is not None
    assert sparse.tiles.written is not None
    assert len(sparse.tiles.written) == 12
    grid = opened_of(ctx, open_request(ctx, "/grid_1e10x1e6", file_id=2))
    assert (grid.flow, grid.square, grid.factors) == ("worker_build", False, (1 << 23, 1 << 10))
    rgb = opened_of(ctx, open_request(ctx, "/images/rgb"))
    assert (rgb.flow, rgb.channels, rgb.decode_bytes) == ("io_build", 3, 256 * 256 * 3)
    stack = opened_of(ctx, open_request(ctx, "/images/stack", index=(9, 0, 0)))
    assert (stack.shape.kind, stack.rows, stack.cols, stack.index) == ("stack", 256, 256, (9, 0, 0))
    assert guarded_calls() == before
    assert spy.reads == []


def test_open_refuses_a_changed_layout(tmp_path: Path, zoo: Path, ctx: IoContext) -> None:
    """A dataset that no longer reads as the requested image raises FileChangedError (M3's
    text); a stack with other plane dimensions picked is accepted; a group, an unknown path
    and an index of the wrong length raise as the plot's open does."""
    open_file(ctx, zoo)
    gray = ImageShape("gray", 0, 1, None, ())
    with pytest.raises(FileChangedError, match="changed on disk"):
        opened_of(ctx, open_request(ctx, "/images/stack", shape=gray, index=(0, 0, 0)))
    rgb = ImageShape("rgb", 0, 1, 2, ())
    with pytest.raises(FileChangedError):
        opened_of(ctx, open_request(ctx, "/images/gray", shape=rgb, index=(0, 0)))
    picked = ImageShape("stack", 0, 2, None, (1,))  # rows along the 16 planes
    opened = opened_of(ctx, open_request(ctx, "/images/stack", shape=picked, index=(0, 4, 0)))
    assert (opened.rows, opened.cols) == (16, 256)
    with pytest.raises(ObjectNotFoundError):
        opened_of(ctx, open_request(ctx, "/images", shape=gray, index=(0, 0)))
    with pytest.raises(SelectionError):
        opened_of(ctx, open_request(ctx, "/images/gray", index=(0, 0, 0)))
    # a file changed on disk under its open handle (a later mtime, as another writer leaves)
    path = tmp_path / "changing.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("img", data=np.zeros((128, 128), dtype=np.float32))
    open_file(ctx, path, file_id=2)
    request = open_request(ctx, "/img", file_id=2)
    opened_of(ctx, request)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    with pytest.raises(FileChangedError):
        opened_of(ctx, request)


def test_open_raises_filter_and_chunk_errors(
    tmp_path: Path, huge_sparse: Path, ctx: IoContext
) -> None:
    """The one-pixel plan of the open refuses an unavailable filter and a chunk larger than the
    budget (with the raise that lets it through) before any build starts."""
    path = tmp_path / "filter.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "img", shape=(128, 128), dtype="f4", chunks=(64, 64), compression=32767,
            allow_unknown_filter=True,
        )  # fmt: skip
        d.id.write_direct_chunk((0, 0), np.ones((64, 64), dtype="f4").tobytes(), filter_mask=0)
    open_file(ctx, path)
    with pytest.raises(FilterUnavailableError):
        opened_of(ctx, open_request(ctx, "/img"))
    open_file(ctx, huge_sparse, file_id=2)
    with pytest.raises(ChunkTooLargeError) as caught:
        opened_of(ctx, open_request(ctx, "/bigchunk_2g", file_id=2))
    need = caught.value.required_raise
    assert need is not None
    raised = opened_of(ctx, open_request(ctx, "/bigchunk_2g", file_id=2, allowance=need))
    assert raised.flow == "worker_build"


def test_virtual_image_with_a_missing_source(tmp_path: Path, ctx: IoContext) -> None:
    """A virtual 128 x 96 image whose source file is missing: the M3 banner text in the
    warnings, no tile record (windows), and an io_build whose overview is the fill."""
    path = tmp_path / "vds.h5"
    with h5py.File(path, "w") as f:
        layout = h5py.VirtualLayout(shape=(128, 96), dtype="f4")
        layout[:] = h5py.VirtualSource(str(tmp_path / "gone.h5"), "data", shape=(128, 96))
        f.create_virtual_dataset("v", layout, fillvalue=-3.0)
    open_file(ctx, path)
    opened = opened_of(ctx, open_request(ctx, "/v"))
    assert opened.warnings == (vds_missing_text(1),)
    assert opened.tiles is None
    assert (opened.flow, opened.decode_bytes) == ("io_build", 128 * 96 * 4)
    drained = drain(ctx, functools.partial(ij.job_image_overview, spec=spec_of(opened), file_id=1))
    done = drained.final
    assert isinstance(done, OverviewDone)
    parts = [p for p in drained.partials if isinstance(p, OverviewPart)] + list(done.parts)
    values = np.concatenate(
        [p.values for p in sorted(parts, key=lambda p: p.row0) if len(p.values)]
    )
    assert bool(np.all(values + parts[0].offset == -3.0))


# ------------------------------------------------------------------------------ overview
def _from_deadline(
    events: list[tuple[str, float, float]],
) -> list[tuple[float, float, float | None]]:
    """One slice of ``job_image_overview``, from its deadline (its last clock read before its
    first step, plus IMAGE_SLICE_MS): each step's start and end and the job's check after it
    (the read that follows the step; None when none does: the overview's last step)."""
    first = next((i for i, e in enumerate(events) if e[0] == "step"), None)
    if first is None:
        return []
    reads = [t for kind, t, _ in events[:first] if kind == "read"]
    assert reads, "the job read its clock before its first step"
    deadline = reads[-1] + ij.IMAGE_SLICE_MS / 1e3
    out: list[tuple[float, float, float | None]] = []
    for i in range(first, len(events)):
        kind, a, b = events[i]
        if kind != "step":
            continue
        after = events[i + 1] if i + 1 < len(events) else None
        check = after[1] - deadline if after is not None and after[0] == "read" else None
        out.append((a - deadline, b - deadline, check))
    return out


def test_overview_continues_after_the_step_that_ends_each_slice(
    huge_sparse: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``job_image_overview`` returns ``Continue`` after the step that crosses IMAGE_SLICE_MS:
    within a slice it starts another step only when its check after the last one found the
    deadline still ahead, it ends a slice only once the deadline has passed, each slice hands
    out a part, and the parts and ``OverviewDone`` hold every overview row exactly once.
    ``/sparse``: 12 reads of 8 MiB gzip chunks, several slices. The deadline and the checks are
    the job's own clock reads: from outside, a step starts a few microseconds after the check
    that let it run (CI timed one 13 µs past the deadline its check had just missed)."""
    open_file(ctx, huge_sparse)
    opened = opened_of(ctx, open_request(ctx, "/sparse"))
    # in order: ("read", t, t) for each clock read of image_jobs, ("step", start, end)
    events: list[tuple[str, float, float]] = []
    real = isc.overview_step

    def timed(*a: Any, **k: Any) -> bool:
        t0 = time.monotonic()
        more = real(*a, **k)
        events.append(("step", t0, time.monotonic()))
        return more

    class JobClock:
        """``image_jobs``' ``time`` module, noting each ``monotonic()`` read."""

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

        def monotonic(self) -> float:
            now = time.monotonic()
            events.append(("read", now, now))
            return now

    monkeypatch.setattr(isc, "overview_step", timed)
    monkeypatch.setattr(ij, "time", JobClock())
    job: Callable[..., object] = functools.partial(
        ij.job_image_overview, spec=spec_of(opened, partial_ms=250.0), file_id=1
    )
    slices: list[list[tuple[float, float, float | None]]] = []
    parts: list[OverviewPart] = []
    while True:
        events.clear()
        value = job(ctx, token())
        slices.append(_from_deadline(events))
        if isinstance(value, Continue):
            if isinstance(value.value, OverviewPart):
                parts.append(value.value)
            job = value.next_job
            continue
        assert isinstance(value, OverviewDone)
        parts.extend(value.parts)
        break
    assert len(slices) >= 3
    for i, s in enumerate(slices):
        handed_out = i < len(slices) - 1  # every slice but the last returned Continue
        for k, (_a, _b, check) in enumerate(s):
            if k < len(s) - 1:  # it went on: its check came before the deadline
                assert check is not None, s
                assert check < 0, s
            elif handed_out:  # it handed out a part: the step had crossed the deadline
                assert check is not None, s
                assert check >= 0, s
    seen = np.zeros(2049, dtype=np.int64)
    for p in parts:
        seen[p.row0 : p.row0 + p.values.shape[0]] += 1
        assert p.offset == -1.0
    assert bool(np.all(seen == 1))
    assert sum(len(s) for s in slices) >= 12


def test_overview_equals_the_scan_and_runs_through_the_io_service(
    zoo: Path, budget: MemoryBudget, qapp: Any
) -> None:
    """The open and the overview as the ``IoService`` runs them (manual mode, payload checks
    on): partial outcomes carry parts, the last outcome the ``OverviewDone``; the overview
    equals brute force."""
    from tinyh5.services.io_service import IoService
    from tinyh5.services.requests import Outcome, Priority

    del qapp
    io_service = IoService(lambda: IoContext(budget), mode="manual", check_payloads=True)
    outcomes: list[Outcome] = []
    try:
        io_service.submit(
            Priority.VISIBLE,
            ("files", 0),
            functools.partial(job_open, file_id=1, path=str(zoo)),
            outcomes.append,
        )
        io_service.run_pending()
        shape = ImageShape("gray", 0, 1, None, ())
        request = ImageRequest(VIEW, 0, 1, "/images/large", shape, (0, 0), Selector.ABS,
                               OVERVIEW_MAX_PIXELS)  # fmt: skip
        outcomes.clear()
        io_service.submit(Priority.VISIBLE, VIEW, functools.partial(ij.job_image_open,
                          request=request), outcomes.append, key=("image-open", VIEW))  # fmt: skip
        io_service.run_pending()
        (out,) = outcomes
        assert out.ok, out.error
        opened = out.value
        assert isinstance(opened, ImageOpened)
        outcomes.clear()
        label = "image overview /images/large"
        io_service.submit(
            Priority.VISIBLE,
            VIEW,
            functools.partial(ij.job_image_overview, spec=spec_of(opened), file_id=1),
            outcomes.append,
            key=("image-overview", VIEW),
            label=label,
        )
        io_service.run_pending()
        assert all(o.ok for o in outcomes), [o.error for o in outcomes]
        assert all(o.partial for o in outcomes[:-1])
        done = outcomes[-1].value
        assert isinstance(done, OverviewDone)
        parts = [o.value for o in outcomes[:-1] if isinstance(o.value, OverviewPart)]
        parts.extend(done.parts)
        overview = np.full((1024, 1024), np.nan, dtype=np.float32)
        for p in parts:
            overview[p.row0 : p.row0 + p.values.shape[0]] = p.values
        acc = BlockAccumulator(0, 2048, 2048, 2, 2, fill=None, offset=0)
        acc.add(direct(zoo, "/images/large"), 0, 0)
        np.testing.assert_array_equal(overview, acc.finish())
        assert done.stats.exact
        assert done.stats.n_finite == 2048 * 2048
        traced = [t for t in io_service.trace() if t.label == label]
        assert len(traced) == len(outcomes)
    finally:
        io_service.close()
    assert budget.used() == 0


# ------------------------------------------------------------------------------ region
def test_region_routes_by_its_estimate(huge_sparse: Path, zoo: Path, ctx: IoContext) -> None:
    """One written ``/sparse`` chunk (8 MiB) is read here; with the I/O cap below it the job
    answers ``worker`` at once, with the worker cap below it too ``overview``; the I/O route's
    values equal ``plan_region``'s, one ``Continue(None, next)`` per step."""
    open_file(ctx, huge_sparse)
    open_file(ctx, zoo, file_id=2)
    req = region(ctx, "/sparse", (512 * 1024, 513 * 1024, 64 * 1024, 65 * 1024), (4, 4))
    drained = drain(ctx, functools.partial(ij.job_image_region, request=req))
    result = drained.final
    assert isinstance(result, RegionResult)
    assert drained.partials == []
    assert (result.route, result.decode_bytes, result.kr, result.kc) == ("io", 8 * MiB, 4, 4)
    assert result.values is not None
    assert result.values.shape == (256, 256)
    rows = np.arange(512 * 1024, 513 * 1024, dtype=np.float64)
    cols = np.arange(64 * 1024, 65 * 1024, dtype=np.float64)
    full = rows[:, None] + cols[None, :] * 2.0**-20
    acc = BlockAccumulator(0, 1024, 1024, 4, 4, fill=None, offset=result.offset)
    acc.add(full, 0, 0)
    np.testing.assert_array_max_ulp(result.values, acc.finish(), maxulp=1)
    worker = ij.job_image_region(ctx, token(), request=req, io_max_bytes=1 * MiB)
    assert isinstance(worker, RegionResult)
    assert (worker.route, worker.values, worker.decode_bytes, worker.offset) == (
        "worker", None, 8 * MiB, 0,
    )  # fmt: skip
    over = ij.job_image_region(
        ctx, token(), request=req, io_max_bytes=1 * MiB, worker_max_bytes=4 * MiB
    )
    assert isinstance(over, RegionResult)
    assert (over.route, over.values) == ("overview", None)
    # several steps: one Continue per step
    big = region(ctx, "/images/large", (0, 2048, 0, 2048), (2, 2), file_id=2)
    drained = drain(ctx, functools.partial(ij.job_image_region, request=big))
    final = drained.final
    assert isinstance(final, RegionResult)
    assert drained.slices == 4  # one read per band of 512 rows
    assert final.values is not None
    assert final.values.shape == (1024, 1024)
    # a routed box is clipped to the plane and carries the request's offset
    clipped = region(ctx, "/sparse", (0, 10**7, 0, 10**7), (512, 512), offset=-1.0)
    routed = ij.job_image_region(ctx, token(), request=clipped)
    assert isinstance(routed, RegionResult)
    assert (routed.r1, routed.c1, routed.route, routed.offset) == (
        1_049_076, 131_372, "worker", -1.0,
    )  # fmt: skip
    assert routed.decode_bytes == 96 * MiB
    too_big = ij.job_image_region(ctx, token(), request=clipped, worker_max_bytes=64 * MiB)
    assert isinstance(too_big, RegionResult)
    assert too_big.route == "overview"


def test_unchunked_estimate_of_a_column_window_is_the_box(zoo: Path, ctx: IoContext) -> None:
    open_file(ctx, zoo)
    req = region(ctx, "/images/gray", (0, 512, 100, 110), (1, 1))
    result = ij.job_image_region(ctx, token(), request=req)
    assert isinstance(result, RegionResult)
    assert (result.route, result.decode_bytes) == ("io", 512 * 10)
    assert result.values is not None
    np.testing.assert_array_equal(
        result.values, direct(zoo, "/images/gray", np.s_[:, 100:110]).astype(np.float32)
    )
    info = ctx.slicer.info(ctx.handle(1), "/images/gray")
    shape, _ = shape_of(ctx, 1, "/images/gray")
    assert isc.decode_estimate(None, info, 0, 512, 100, 110, image=shape) == 512 * 10


def test_dropped_continuations_return_their_budget_without_gc(
    huge_sparse: Path, zoo: Path, ctx: IoContext
) -> None:
    """A dropped overview or region continuation holds only plain state and a lease: dropping
    it returns ``budget.used()`` to its start value by reference counting (no ``gc.collect()``,
    M4 rule 42); a slice cancelled inside raises and leaves nothing either."""
    open_file(ctx, huge_sparse)
    open_file(ctx, zoo, file_id=2)
    budget = ctx.budget
    opened = opened_of(ctx, open_request(ctx, "/sparse"))
    spec = spec_of(opened)
    big = region(ctx, "/images/large", (0, 2048, 0, 2048), (2, 2), file_id=2)
    # warm up: NodeInfo snapshots, chunk listings and descriptions are kept on purpose
    drain(ctx, functools.partial(ij.job_image_region, request=big))
    gc.disable()
    try:
        start = budget.used()
        value = ij.job_image_overview(ctx, token(), spec=spec, file_id=1)
        assert isinstance(value, Continue)
        assert budget.used() > start  # the band accumulator is reserved
        del value
        assert budget.used() == start
        value = ij.job_image_region(ctx, token(), request=big)
        assert isinstance(value, Continue)
        assert budget.used() > start
        del value
        assert budget.used() == start
        stale = token()
        stale.cancel()
        with pytest.raises(Cancelled):
            ij.job_image_overview(ctx, stale, spec=spec, file_id=1)
        assert budget.used() == start
        first = ij.job_image_region(ctx, token(), request=big)
        assert isinstance(first, Continue)
        with pytest.raises(Cancelled):
            first.next_job(ctx, stale)
        del first
        assert budget.used() == start
    finally:
        gc.enable()


# ------------------------------------------------------------------------------ pixel
def test_pixel_values_are_the_stored_ones(
    tmp_path: Path, zoo: Path, huge_sparse: Path, ctx: IoContext
) -> None:
    """int64 near 2^62 exact, RGB as a tuple of ints, a complex value as stored, a pixel of an
    unwritten ``/sparse`` chunk its fill, a written one its formula."""
    path = tmp_path / "pixels.h5"
    big = np.zeros((96, 80), dtype=np.int64)
    big[5, 7] = (1 << 62) + 12_345
    cplx = np.zeros((64, 64), dtype=np.complex128)
    cplx[3, 4] = 1.5 - 2.25j
    with h5py.File(path, "w") as f:
        f.create_dataset("big", data=big, chunks=(32, 40))
        f.create_dataset("cplx", data=cplx)
    open_file(ctx, path)
    open_file(ctx, zoo, file_id=2)
    open_file(ctx, huge_sparse, file_id=3)

    def pixel(file_id: int, name: str, index: tuple[int, ...], channels: int = 0) -> Any:
        value = ij.job_image_pixel(
            ctx,
            token(),
            request=PixelRequest(VIEW, 4, file_id, name, index, channels, Selector.ABS),
        )
        assert isinstance(value, PixelValue)
        assert_plain(value)
        assert (value.view, value.gen, value.index) == (VIEW, 4, index)
        return value.value

    got = pixel(1, "/big", (5, 7))
    assert isinstance(got, np.int64)
    assert int(got) == (1 << 62) + 12_345
    assert complex(pixel(1, "/cplx", (3, 4))) == 1.5 - 2.25j
    rgb = direct(zoo, "/images/rgb")
    assert pixel(2, "/images/rgb", (10, 20, 0), 3) == tuple(int(v) for v in rgb[10, 20])
    stack = direct(zoo, "/images/stack")
    assert int(pixel(2, "/images/stack", (9, 100, 7))) == int(stack[9, 100, 7])
    assert float(pixel(3, "/sparse", (5000, 5000))) == -1.0
    row, col = 512 * 1024 + 3, 64 * 1024 + 5
    assert float(pixel(3, "/sparse", (row, col))) == row + col * 2.0**-20
    with pytest.raises(SelectionError):
        pixel(1, "/big", (5,))
    with pytest.raises(SelectionError):
        pixel(1, "/big", (500, 0))


def test_descriptions_are_kept_per_file_version(
    zoo: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open describes the dataset afresh; overview and region jobs reuse that description
    (no attribute read per zoom)."""
    calls: list[str] = []
    real = describe_columns

    def counted(*a: Any, **k: Any) -> Any:
        calls.append(a[2])
        return real(*a, **k)

    monkeypatch.setattr(ij, "describe_columns", counted)
    open_file(ctx, zoo)
    opened = opened_of(ctx, open_request(ctx, "/images/large"))
    assert calls == ["/images/large"]
    drain(ctx, functools.partial(ij.job_image_overview, spec=spec_of(opened), file_id=1))
    for k in ((1, 1), (2, 2), (4, 4)):
        req = region(ctx, "/images/large", (0, 256, 0, 256), k)
        drain(ctx, functools.partial(ij.job_image_region, request=req))
    assert calls == ["/images/large"]
    opened_of(ctx, open_request(ctx, "/images/large"))
    assert calls == ["/images/large", "/images/large"]
    shape = reduced_shape(2048, 2048, *opened.factors)
    assert shape == (1024, 1024)

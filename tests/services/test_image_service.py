"""``ImageService`` (Milestone 5a contract 4.3, 3.3, 3.4, 3.9, 8.1.2 "test_image_service.py").

First with a manual-mode ``IoService`` (jobs run when the test calls ``run``), a queued
``FakeWorker`` whose ``IMAGE_OVERVIEW`` and ``IMAGE_REGION`` step jobs run on ``image_scan``
(``tests/fakes/image_steps.py``) and the real ``BrowseService``: the open flows (constant,
io_build, worker_build, detail_only) and their ``updated`` phases, the worker build's task,
stop and rebuild, stale replies, region routing (io / worker with ``RegionPart``\\ s / overview)
and the previous worker region cancelled, refusals passed on unchanged, pixels, restarts,
crashes, file events, the raise and shutdown. Then with a real spawned worker (thread-mode
``IoService``): the ``/sparse`` build, a streamed ``/sparse`` region (and its refusal at the
256 MiB budget), cancel, restart and crash."""

from __future__ import annotations

import dataclasses
import functools
import os
import pickle
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import image_steps
from tests.fakes.worker import FakeWorker
from tests.guard import allow_direct_reads
from tests.services.plain import assert_plain
from tinyh5.core.budget import READ_SCRATCH, WORKER, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.imaging import OVERVIEW_MAX_PIXELS, BlockAccumulator, reduced_shape
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import image_scan as isc
from tinyh5.services.browse import BrowseService
from tinyh5.services.image_service import (
    FILE_NOT_OPEN,
    LABEL_CHARS,
    WORKER_UNAVAILABLE,
    ImageService,
    task_label,
)
from tinyh5.services.image_types import (
    IMAGE_VIEW,
    ImageFailed,
    ImageOpened,
    ImageRequest,
    ImageShape,
    ImageUpdate,
    OverviewSpec,
    PixelRequest,
    PixelValue,
    RegionPart,
    RegionRequest,
    RegionResult,
    image_shape,
)
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import ImagePort, WorkerPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

VIEW: ViewKey = IMAGE_VIEW
REGION_VIEW: ViewKey = ("image-region", 0)
#: Written chunk (tile row, tile column) of ``/sparse`` that regions centre on (8.6).
SPARSE_TILE = (512, 64)
SPARSE_CHUNK = 1024
WAIT_MS = 120_000

type Array = np.ndarray[Any, Any]


# ---------------------------------------------------------------------------------- harness
class FakeStatProbe:
    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        del paths, done, timeout_s

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@dataclass
class Seen:
    """Every signal of the service, each payload checked plain and pickled."""

    opened: list[ImageOpened] = field(default_factory=list)
    updates: list[ImageUpdate] = field(default_factory=list)
    parts: list[RegionPart] = field(default_factory=list)
    regions: list[RegionResult] = field(default_factory=list)
    pixels: list[PixelValue] = field(default_factory=list)
    failed: list[ImageFailed] = field(default_factory=list)
    order: list[str] = field(default_factory=list)

    def connect(self, image: ImageService) -> None:
        for name, signal_ in (
            ("opened", image.opened),
            ("updates", image.updated),
            ("parts", image.regionPart),
            ("regions", image.regionReady),
            ("pixels", image.pixelReady),
            ("failed", image.failed),
        ):
            signal_.connect(functools.partial(self._record, name))

    def _record(self, name: str, value: object) -> None:
        assert_plain(value, max_items=None)
        pickle.loads(pickle.dumps(value))  # noqa: S301  (must pickle; crosses no pipe here)
        getattr(self, name).append(value)
        self.order.append(name)

    def emitted(self) -> int:
        return len(self.order)


def info_of(path: Path, dataset: str) -> NodeInfo:
    """The dataset's NodeInfo (metadata only), as the panel's inspect gives it."""
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(str(path), budget) as handle:
            return slicer.info(handle, dataset)
    finally:
        slicer.close()


def shape_of(path: Path, dataset: str) -> tuple[ImageShape, tuple[int, ...]]:
    info = info_of(path, dataset)
    shape = image_shape(info)
    assert isinstance(shape, ImageShape), shape
    return shape, tuple(0 for _ in info.shape or ())


@dataclass
class Rig:
    image: ImageService
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    budget: MemoryBudget
    seen: Seen
    paths: dict[int, Path] = field(default_factory=dict)

    def run(self) -> int:
        """Run the I/O thread's and the worker's queues until both are idle."""
        total = 0
        while True:
            ran = self.io.run_pending() + self.worker.run_pending()
            total += ran
            if not ran:
                return total

    def open_file(self, path: Path) -> int:
        file_id = self.browse.open_file(str(path))
        self.io.run_pending()
        assert self.browse.file_info(file_id) is not None
        self.paths[file_id] = path
        return file_id

    def request(
        self,
        file_id: int,
        dataset: str,
        *,
        index: tuple[int, ...] | None = None,
        allowance: int = 0,
        max_pixels: int = OVERVIEW_MAX_PIXELS,
        gen: int | None = None,
    ) -> ImageRequest:
        shape, zero = shape_of(self.paths[file_id], dataset)
        gen = self.image.bump(VIEW) if gen is None else gen
        return ImageRequest(
            VIEW, gen, file_id, dataset, shape, index if index is not None else zero,
            Selector.ABS, max_pixels, allowance,
        )  # fmt: skip

    def open(self, file_id: int, dataset: str, *, run: bool = True, **kw: Any) -> ImageRequest:
        request = self.request(file_id, dataset, **kw)
        self.image.open(request)
        if run:
            self.run()
        return request

    def builds(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.IMAGE_OVERVIEW]

    def regions(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.IMAGE_REGION]

    def labels(self) -> list[str]:
        return [t.label for t in self.io.trace() if not t.partial]

    def task(self) -> Any:
        (task,) = self.tasks._tasks.values()
        return task


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget, tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory(*, worker_budget: int = 256 * MiB, **kw: Any) -> Rig:
        io = IoService(lambda: IoContext(budget), mode="manual", check_payloads=True)
        worker = FakeWorker(MemoryBudget(worker_budget), step_jobs=image_steps.handlers())
        tasks = TaskRegistry()
        browse = BrowseService(
            io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
        )
        settings = Settings(tmp_path / f"settings{len(made)}.ini")
        kw.setdefault("partial_ms", 0.0)
        image = ImageService(io, cast(WorkerPort, worker), browse, tasks, budget, settings, **kw)
        seen = Seen()
        seen.connect(image)
        rig = Rig(image, browse, io, worker, tasks, budget, seen)
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.image.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
    for rig in made:
        assert rig.budget.used() == 0, rig.budget.snapshot()
        assert rig.worker.budget.used() == 0, rig.worker.budget.snapshot()
        rig.image.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make: Callable[..., Rig]) -> Rig:
    return make()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


# ---------------------------------------------------------------------------------- oracles
def direct(path: Path, dataset: str, selection: Any = ()) -> Array:
    with h5py.File(path, "r") as f, allow_direct_reads():
        return np.asarray(f[dataset][selection])


def assemble(parts: Sequence[Any], shape: tuple[int, ...], dtype: Any = np.float32) -> Array:
    """Place parts (``row0`` and ``values``) into one array; every row exactly once."""
    fill: Any = np.nan if np.dtype(dtype).kind == "f" else 0
    out = np.full(shape, fill, dtype=dtype)
    seen = np.zeros(shape[0], dtype=np.int64)
    for part in parts:
        n = int(part.values.shape[0])
        out[part.row0 : part.row0 + n] = part.values
        seen[part.row0 : part.row0 + n] += 1
    assert bool(np.all(seen == 1)), np.flatnonzero(seen != 1)[:10]
    return out


def overview_of(seen: Seen, build_id: int | None = None) -> tuple[Array, int | float, Any]:
    """The overview a build delivered (its partials and its end), its offset and stats."""
    updates = [u for u in seen.updates if build_id is None or u.build_id == build_id]
    (done,) = [u.done for u in updates if u.done is not None]
    parts = [u.part for u in updates if u.part is not None and u.part.values.shape[0]]
    parts += list(done.parts)
    offsets = {p.offset for p in parts}
    assert len(offsets) <= 1, offsets
    first = parts[0].values
    rows = sum(int(p.values.shape[0]) for p in parts)
    shape = (rows, *first.shape[1:])
    return assemble(parts, shape, first.dtype), (offsets.pop() if offsets else 0), done.stats


def build_in_process(path: Path, spec: OverviewSpec) -> tuple[Array, int | float, Any]:
    """The same overview built with ``image_scan`` on a Slicer of its own (the oracle the
    worker must equal), its offset and statistics."""
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    parts: list[Any] = []
    try:
        with LocalH5File(str(path), budget) as handle:
            column, tiles = image_steps.image_inputs(
                slicer, handle, spec.path, spec.shape, spec.index
            )
            state = isc.plan_overview(slicer, handle, spec, column=column, tiles=tiles)
            try:
                while True:
                    more = isc.overview_step(state, slicer, handle, check=lambda: None)
                    part = isc.overview_part(state, now=time.monotonic(), force=True)
                    if part is not None and part.values.shape[0]:
                        parts.append(part)
                    if not more:
                        break
                done = isc.overview_done(state)
            finally:
                isc.close_overview(state)
    finally:
        slicer.close()
    parts += list(done.parts)
    first = parts[0].values
    rows = sum(int(p.values.shape[0]) for p in parts)
    return assemble(parts, (rows, *first.shape[1:]), first.dtype), parts[0].offset, done.stats


def region_in_process(path: Path, request: RegionRequest) -> RegionResult:
    """The region read on the I/O route in process (``keep_rows=True``)."""
    budget = MemoryBudget(1024 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(str(path), budget) as handle:
            column, tiles = image_steps.image_inputs(
                slicer, handle, request.path, request.shape, request.index
            )
            state = isc.plan_region(
                slicer, handle, request, column=column, tiles=tiles, keep_rows=True
            )
            try:
                while isc.region_step(state, slicer, handle, check=lambda: None):
                    pass
                return isc.region_result(state, route="io")
            finally:
                isc.close_region(state)
    finally:
        slicer.close()


def spec_of(opened: ImageOpened, build_id: int = 1) -> OverviewSpec:
    return OverviewSpec(
        opened.view, opened.gen, build_id, opened.path, opened.shape, opened.index, opened.part,
        opened.rows, opened.cols, opened.channels, opened.factors, 0.0,
    )  # fmt: skip


def region_request(
    request: ImageRequest,
    box: tuple[int, int, int, int],
    k: tuple[int, int],
    *,
    seq: int = 1,
    view: ViewKey = VIEW,
    gen: int | None = None,
    offset: int | float | None = None,
) -> RegionRequest:
    return RegionRequest(
        view, request.gen if gen is None else gen, seq, request.file_id, request.path,
        request.shape, request.index, request.part, *box, *k, offset,
    )  # fmt: skip


def sparse_box(tiles: int) -> tuple[int, int, int, int]:
    """A box of ``tiles`` × ``tiles`` chunks whose top-left chunk is the one before
    :data:`SPARSE_TILE` (three written chunks on its diagonal)."""
    r0 = (SPARSE_TILE[0] - 1) * SPARSE_CHUNK
    c0 = (SPARSE_TILE[1] - 1) * SPARSE_CHUNK
    return r0, r0 + tiles * SPARSE_CHUNK, c0, c0 + tiles * SPARSE_CHUNK


def same(a: Array, b: Array) -> bool:
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


# ---------------------------------------------------------------------------------- basics
def test_the_service_is_an_image_port(rig: Rig) -> None:
    port: ImagePort = rig.image
    for name in ("opened", "updated", "regionPart", "regionReady", "pixelReady", "failed"):
        assert hasattr(port, name)
    assert port.worker_available()
    rig.worker.state = "unavailable"
    assert not port.worker_available()


def test_task_label_keeps_the_names_end() -> None:
    assert task_label("sparse") == "Building image overview of sparse"
    long = "x" * 200 + "_end"
    label = task_label(long)
    assert len(label) == LABEL_CHARS
    assert label.startswith("Building image overview of ...")
    assert label.endswith("_end")


def test_bump_and_generations(rig: Rig) -> None:
    assert rig.image.generation(VIEW) == 0
    assert rig.image.bump(VIEW) == 1
    assert rig.image.bump(REGION_VIEW) == 1
    assert rig.image.generation(VIEW) == 1
    assert rig.image.generation(REGION_VIEW) == 1


# ---------------------------------------------------------------------------------- flows
def test_flow_constant_reads_nothing_and_builds_nothing(rig: Rig, contig: Path) -> None:
    """``/contig_2d_400g`` (unallocated): ``opened`` holds the complete overview and exact
    statistics; no build, no task, no worker request."""
    file_id = rig.open_file(contig)
    rig.open(file_id, "/contig_2d_400g")
    (opened,) = rig.seen.opened
    assert opened.flow == "constant"
    assert opened.overview is not None
    assert opened.overview.shape == reduced_shape(opened.rows, opened.cols, *opened.factors)
    assert opened.stats is not None
    assert opened.stats.exact
    assert rig.seen.updates == []
    assert rig.builds() == []
    assert len(rig.tasks) == 0
    rig.image.rebuild_overview(VIEW)  # nothing to build
    rig.run()
    assert rig.seen.updates == []
    assert rig.seen.failed == []


def test_flow_io_build_of_images_large(rig: Rig, zoo: Path) -> None:
    """``/images/large`` (2048² uint8, 4 MiB decoded): an I/O build with partials then the end;
    the overview equals the brute-force block means and the statistics are exact; no task and
    no worker request."""
    file_id = rig.open_file(zoo)
    rig.open(file_id, "/images/large")
    (opened,) = rig.seen.opened
    assert opened.flow == "io_build"
    phases = [u.phase for u in rig.seen.updates]
    assert phases[-1] == "complete"
    assert set(phases[:-1]) <= {"building"}
    assert len({u.build_id for u in rig.seen.updates}) == 1
    overview, offset, stats = overview_of(rig.seen)
    assert offset == 0
    values = direct(zoo, "/images/large")
    fr, fc = opened.factors
    acc = BlockAccumulator(0, values.shape[0], values.shape[1], fr, fc, fill=None, offset=0)
    acc.add(values, 0, 0)
    assert same(overview, acc.finish())
    assert stats.exact
    assert (stats.n_finite, stats.min, stats.max) == (values.size, values.min(), values.max())
    assert rig.builds() == []
    assert len(rig.tasks) == 0
    assert any(label.startswith("image overview /images/large") for label in rig.labels())


def test_flow_worker_build_of_sparse_with_its_task(rig: Rig, sparse: Path, qtbot: QtBot) -> None:
    """``/sparse`` (96 MiB written, > 48 MiB): a worker build (METADATA) with the task
    "Building image overview of sparse" and its progress; partials from the fake process;
    the overview equals the in-process build bit for bit and its statistics count every fill
    pixel."""
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    (opened,) = rig.seen.opened
    assert opened.flow == "worker_build"
    (build,) = rig.builds()
    assert build.priority == int(Priority.METADATA)
    task = rig.task()
    assert task.label == "Building image overview of sparse"
    progress: list[float] = []
    while rig.worker.run_pending(max_jobs=1):
        if rig.tasks._tasks:
            progress.append(rig.task().progress or 0.0)
        rig.io.run_pending()
    assert progress == sorted(progress)
    assert progress[-1] > 0.5
    assert len(rig.tasks) == 0  # the task ended with the build
    phases = [u.phase for u in rig.seen.updates]
    assert phases.count("building") >= 2
    assert phases[-1] == "complete"
    parts = [u.part for u in rig.seen.updates if u.part is not None]
    assert {p.pid for p in parts} == {os.getpid()}  # the fake runs its steps here
    got, offset, stats = overview_of(rig.seen)
    spec = cast(OverviewSpec, build.spec)
    want, want_offset, want_stats = build_in_process(sparse, spec)
    assert offset == want_offset
    assert same(got, want)
    assert stats == want_stats
    assert stats.exact
    assert stats.rows == opened.rows * opened.cols
    assert spec.partial_ms == 0.0
    assert spec.allow_temporary_budget == 0
    assert spec.build_id == rig.seen.updates[0].build_id
    del qtbot


def test_detail_only_without_the_worker(rig: Rig, sparse: Path, qtbot: QtBot) -> None:
    """With the worker unavailable a worker build opens as ``"detail_only"``: no build, no
    task; Build Overview Again fails with the unavailable error on the next pass; once the
    worker is back it builds."""
    file_id = rig.open_file(sparse)
    rig.worker.state = "unavailable"
    rig.open(file_id, "/sparse")
    (opened,) = rig.seen.opened
    assert opened.flow == "detail_only"
    assert rig.builds() == []
    assert len(rig.tasks) == 0
    rig.image.rebuild_overview(VIEW)
    assert rig.seen.failed == []  # never inside the call
    qtbot.waitUntil(lambda: bool(rig.seen.failed), timeout=5_000)
    (failed,) = rig.seen.failed
    assert (failed.op, failed.error) == ("overview", WORKER_UNAVAILABLE)
    assert failed.gen == opened.gen
    rig.worker.state = "ready"
    rig.image.rebuild_overview(VIEW)
    assert len(rig.tasks) == 1
    rig.run()
    assert rig.seen.updates[-1].phase == "complete"
    assert len(rig.tasks) == 0


def test_stop_keeps_the_built_rows_and_rebuild_starts_a_new_build(
    rig: Rig, sparse: Path, qtbot: QtBot
) -> None:
    """Stop: the worker job is cancelled, the task ends, ``updated(phase="stopped")`` comes on
    the next pass with the build's id; Build Overview Again is a new build (a new id) that
    completes."""
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=3)
    building = [u for u in rig.seen.updates if u.phase == "building"]
    assert building
    first_id = building[0].build_id
    (build,) = rig.builds()
    rig.image.stop_overview(VIEW)
    assert build.rid in rig.worker.cancelled
    assert len(rig.tasks) == 0
    count = len(rig.seen.updates)
    assert rig.seen.updates[-1].phase == "building"  # not inside the call
    qtbot.waitUntil(lambda: len(rig.seen.updates) == count + 1, timeout=5_000)
    stopped = rig.seen.updates[-1]
    assert stopped.phase == "stopped"
    assert (stopped.build_id, stopped.part, stopped.done) == (first_id, None, None)
    rig.run()
    assert rig.seen.updates[-1] is stopped
    rig.image.stop_overview(VIEW)  # nothing runs: nothing happens
    rig.image.rebuild_overview(VIEW)
    assert len(rig.tasks) == 1
    rig.run()
    second = rig.seen.updates[-1]
    assert second.phase == "complete"
    assert second.build_id != first_id
    assert len(rig.builds()) == 2
    assert len(rig.tasks) == 0
    qtbot.wait(20)
    assert rig.seen.updates[-1] is second  # no late "stopped"


def test_the_tasks_cancel_is_the_stop(rig: Rig, sparse: Path, qtbot: QtBot) -> None:
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    (task_id,) = list(rig.tasks._tasks)
    rig.tasks.cancel(task_id)
    assert len(rig.tasks) == 0
    qtbot.waitUntil(lambda: rig.seen.updates[-1].phase == "stopped", timeout=5_000)
    rig.run()
    assert [u.phase for u in rig.seen.updates].count("stopped") == 1


def test_stale_results_are_dropped(rig: Rig, zoo: Path, sparse: Path) -> None:
    """A bump before the open ran, or while a worker build runs: nothing of the older
    generation is emitted; an open of an older generation is dropped unanswered; an open of a
    newer one is adopted."""
    file_id = rig.open_file(zoo)
    request = rig.open(file_id, "/images/large", run=False)
    rig.image.bump(VIEW)
    rig.run()
    assert rig.seen.emitted() == 0
    rig.image.open(request)  # made for an older generation
    rig.run()
    assert rig.seen.emitted() == 0

    sparse_id = rig.open_file(sparse)
    rig.open(sparse_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    emitted = rig.seen.emitted()
    gen = rig.image.bump(VIEW)
    assert len(rig.tasks) == 0
    rig.run()
    assert rig.seen.emitted() == emitted
    assert all(u.gen < gen for u in rig.seen.updates)

    ahead = rig.request(file_id, "/images/gray", gen=gen + 3)
    rig.image.open(ahead)
    rig.run()
    assert rig.image.generation(VIEW) == gen + 3
    assert rig.seen.opened[-1].gen == gen + 3
    assert rig.seen.updates[-1].phase == "complete"


def test_open_of_a_file_that_is_not_open_fails_on_the_next_pass(rig: Rig, qtbot: QtBot) -> None:
    gen = rig.image.bump(VIEW)
    shape = ImageShape("gray", 0, 1, None, ())
    rig.image.open(ImageRequest(VIEW, gen, 77, "/x", shape, (0, 0), Selector.ABS, 1 << 16))
    assert rig.seen.failed == []
    qtbot.waitUntil(lambda: bool(rig.seen.failed), timeout=5_000)
    (failed,) = rig.seen.failed
    assert (failed.op, failed.gen, failed.error) == ("open", gen, FILE_NOT_OPEN)


def test_open_failures_keep_their_error(rig: Rig, zoo: Path, tmp_path: Path) -> None:
    """A path that is no dataset, a changed layout: ``failed(op="open")`` with the error."""
    file_id = rig.open_file(zoo)
    shape = ImageShape("gray", 0, 1, None, ())
    gen = rig.image.bump(VIEW)
    rig.image.open(ImageRequest(VIEW, gen, file_id, "/nope", shape, (0, 0), Selector.ABS, 1 << 16))
    rig.run()
    (failed,) = rig.seen.failed
    assert failed.op == "open"
    assert failed.error.kind == "ObjectNotFoundError"
    stack, _ = shape_of(zoo, "/images/stack")
    gen = rig.image.bump(VIEW)
    wrong = ImageRequest(VIEW, gen, file_id, "/images/large", stack, (0, 0), Selector.ABS, 1 << 16)
    rig.image.open(wrong)
    rig.run()
    assert rig.seen.failed[-1].error.kind == "FileChangedError"
    assert rig.seen.opened == []
    del tmp_path


def test_stack_planes_and_colour_images(rig: Rig, zoo: Path) -> None:
    """``/images/stack`` plane 5 equals that plane's block means; ``/images/rgb`` builds a
    ``uint8`` overview equal to its pixels."""
    file_id = rig.open_file(zoo)
    rig.open(file_id, "/images/stack", index=(5, 0, 0))
    overview, offset, _ = overview_of(rig.seen)
    (opened,) = rig.seen.opened
    plane = direct(zoo, "/images/stack", 5)
    acc = BlockAccumulator(0, plane.shape[0], plane.shape[1], *opened.factors, fill=None,
                           offset=offset)  # fmt: skip
    acc.add(plane, 0, 0)
    assert same(overview, acc.finish())

    rig.open(file_id, "/images/rgb")
    rgb, offset, stats = overview_of(rig.seen, rig.seen.updates[-1].build_id)
    assert rgb.dtype == np.uint8
    assert offset == 0
    pixels = direct(zoo, "/images/rgb")
    assert rig.seen.opened[-1].factors == (1, 1)
    assert np.array_equal(rgb, pixels)
    assert stats.min is None


# ---------------------------------------------------------------------------------- regions
def test_region_routes_io_worker_and_overview(make: Callable[..., Rig], sparse: Path) -> None:
    """The I/O job's estimate routes: ≤ the I/O cap → ``regionReady(route="io")`` with values;
    ≤ the worker cap → ``WOp.IMAGE_REGION`` (VISIBLE): its bands as ``regionPart`` (one per
    band, every row once) then ``regionReady(route="worker", values=None)``, equal to the I/O
    read; above → ``route="overview"`` without a worker request."""
    rig = make(io_region_max_bytes=8 * MiB, worker_region_max_bytes=16 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)  # the build is not this test's

    small = region_request(request, sparse_box(1), (2, 2), seq=1)  # one written chunk: 8 MiB
    rig.image.request_region(small)
    rig.run()
    (io_result,) = rig.seen.regions
    assert io_result.route == "io"
    assert io_result.values is not None
    assert same(io_result.values, cast(Array, region_in_process(sparse, small).values))

    box = sparse_box(2)  # two written chunks: 16 MiB
    worker = region_request(request, box, (2, 2), seq=2)
    rig.image.request_region(worker)
    rig.run()
    (wreq,) = rig.regions()
    assert int(wreq.priority) == 0  # VISIBLE
    assert wreq.spec == worker
    result = rig.seen.regions[-1]
    assert (result.route, result.values, result.seq) == ("worker", None, 2)
    assert result.decode_bytes == 16 * MiB
    parts = [p for p in rig.seen.parts if p.seq == 2]
    trace = image_steps.REGIONS[wreq.rid]
    assert len(parts) == len(trace.rows) == 2  # one per band of 1,024 data rows
    assert all(n <= trace.band_rows for _, n in trace.rows)
    shape = reduced_shape(box[1] - box[0], box[3] - box[2], 2, 2)
    want = region_in_process(sparse, worker)
    assert {p.offset for p in parts} == {want.offset}
    assert same(assemble(parts, shape), cast(Array, want.values))

    big = region_request(request, sparse_box(3), (2, 2), seq=3)  # 24 MiB written
    rig.image.request_region(big)
    rig.run()
    assert rig.seen.regions[-1].route == "overview"
    assert rig.seen.regions[-1].values is None
    assert len(rig.regions()) == 1
    assert rig.seen.failed == []


def test_without_the_worker_a_large_region_is_drawn_from_the_overview(
    make: Callable[..., Rig], sparse: Path
) -> None:
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    rig.worker.state = "unavailable"
    rig.image.request_region(region_request(request, sparse_box(3), (2, 2)))
    rig.run()
    (result,) = rig.seen.regions
    assert (result.route, result.values) == ("overview", None)
    assert rig.regions() == []


def test_a_newer_region_cancels_the_previous_worker_region(
    make: Callable[..., Rig], sparse: Path
) -> None:
    """Single flight: the second request cancels the first one's worker job; only the second
    one's bands and result are emitted. A region of the region view works alike."""
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    first = region_request(request, sparse_box(3), (2, 2), seq=1)
    rig.image.request_region(first)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)  # the plan and a step
    (old,) = rig.regions()
    second = region_request(request, sparse_box(3), (4, 4), seq=2)
    rig.image.request_region(second)
    assert old.rid in rig.worker.cancelled
    rig.run()
    assert [r.seq for r in rig.seen.regions] == [2]
    assert {p.seq for p in rig.seen.parts} <= {1, 2}
    assert [p for p in rig.seen.parts if p.seq == 2]
    assert rig.seen.regions[-1].kr == 4

    gen = rig.image.bump(REGION_VIEW)
    third = region_request(request, sparse_box(3), (2, 2), seq=3, view=REGION_VIEW, gen=gen)
    rig.image.request_region(third)
    rig.run()
    assert rig.seen.regions[-1].seq == 3
    assert rig.seen.regions[-1].view == REGION_VIEW
    stale = region_request(request, sparse_box(1), (2, 2), seq=4, view=REGION_VIEW, gen=gen - 1)
    rig.image.request_region(stale)
    rig.run()
    assert rig.seen.regions[-1].seq == 3


def test_a_bump_or_cancel_stops_the_regions(make: Callable[..., Rig], sparse: Path) -> None:
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    rig.image.request_region(region_request(request, sparse_box(3), (2, 2), seq=1))
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=1)
    (job,) = rig.regions()
    rig.image.cancel(REGION_VIEW)  # the image's regions, whatever view they name
    assert job.rid in rig.worker.cancelled
    rig.run()
    assert rig.seen.regions == []

    gen = rig.image.generation(VIEW)
    rig.image.request_region(region_request(request, sparse_box(3), (2, 2), seq=2, gen=gen))
    rig.io.run_pending()
    rig.image.bump(VIEW)
    rig.run()
    assert rig.seen.regions == []
    assert rig.seen.parts == []


def test_a_region_refused_for_memory_is_passed_on_unchanged(
    make: Callable[..., Rig], sparse: Path
) -> None:
    """At the 256 MiB budget's worker share (38.4 MiB) the worker cannot read a ``/sparse``
    chunk beside a region accumulator: the refusal is ``failed(op="region")`` with the
    ``BudgetExceededError`` as the worker gave it (its ``required_raise`` in the detail), sent
    once; the service never retries at another stride (the controller does, 3.4 #4)."""
    share = MemoryBudget(256 * MiB).limit(WORKER)
    rig = make(io_region_max_bytes=8 * MiB, worker_budget=share)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    region = region_request(request, sparse_box(3), (2, 2), seq=5)
    rig.image.request_region(region)
    rig.run()
    assert rig.seen.regions == []
    (failed,) = rig.seen.failed
    assert (failed.view, failed.gen, failed.op) == (VIEW, region.gen, "region")
    assert failed.error.kind == "BudgetExceededError"
    assert len(rig.regions()) == 1
    assert rig.worker.budget.used(READ_SCRATCH) == 0


def test_an_io_region_refused_for_memory_is_passed_on(
    make: Callable[..., Rig], zoo: Path, budget: MemoryBudget
) -> None:
    """A refusal on the I/O route (the UI budget's read_scratch exhausted) is
    ``failed(op="region")`` too, with ``required_raise``."""
    rig = make()
    file_id = rig.open_file(zoo)
    request = rig.open(file_id, "/images/large", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    hog = budget.reserve(READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True) - 1 * MiB,
                         borrow=True)  # fmt: skip
    try:
        rig.image.request_region(region_request(request, (0, 2048, 0, 2048), (1, 1)))
        rig.run()
    finally:
        hog.release()
    (failed,) = rig.seen.failed
    assert failed.op == "region"
    assert failed.error.kind == "BudgetExceededError"
    assert rig.regions() == []


# ---------------------------------------------------------------------------------- worker ends
def test_worker_restarted_resubmits_a_build_once_then_fails(rig: Rig, sparse: Path) -> None:
    """``WORKER_RESTARTED``: the build is resubmitted once with a new ``build_id`` whose first
    update carries ``restarted=True`` (the task stays); a second restart of it is a crash."""
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    first = rig.seen.updates[-1].build_id
    rig.worker.restart()
    assert len(rig.builds()) == 2
    assert len(rig.tasks) == 1
    rig.worker.run_pending(max_jobs=2)
    resumed = [u for u in rig.seen.updates if u.build_id != first]
    assert resumed
    assert resumed[0].restarted
    assert not any(u.restarted for u in resumed[1:])
    rig.worker.restart()
    assert len(rig.builds()) == 2
    (failed,) = rig.seen.failed
    assert (failed.op, failed.error.kind) == ("overview", "WorkerCrashed")
    assert len(rig.tasks) == 0
    rig.run()
    assert rig.seen.updates[-1].phase == "building"


def test_a_completed_resubmitted_build_equals_the_in_process_one(rig: Rig, sparse: Path) -> None:
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=3)
    rig.worker.restart()
    rig.run()
    last = rig.seen.updates[-1]
    assert last.phase == "complete"
    got, offset, _ = overview_of(rig.seen, last.build_id)
    want, want_offset, _ = build_in_process(sparse, cast(OverviewSpec, rig.builds()[-1].spec))
    assert offset == want_offset
    assert same(got, want)


def test_worker_crash_fails_the_build_and_the_region(
    make: Callable[..., Rig], sparse: Path
) -> None:
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    rig.image.request_region(region_request(request, sparse_box(3), (2, 2)))
    rig.io.run_pending()
    assert len(rig.regions()) == 1
    rig.worker.crash()
    ops = sorted((f.op, f.error.kind) for f in rig.seen.failed)
    assert ops == [("overview", "WorkerCrashed"), ("region", "WorkerCrashed")]
    assert len(rig.tasks) == 0
    rig.run()
    assert len(rig.seen.failed) == 2


def test_a_restarted_worker_region_is_resubmitted_once(
    make: Callable[..., Rig], sparse: Path
) -> None:
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.image.cancel(VIEW)
    region = region_request(request, sparse_box(3), (2, 2), seq=9)
    rig.image.request_region(region)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=1)
    rig.worker.restart()
    assert len(rig.regions()) == 2
    rig.run()
    assert [(r.seq, r.route) for r in rig.seen.regions] == [(9, "worker")]
    rig.image.request_region(dataclasses.replace(region, seq=10))
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=1)
    rig.worker.restart()
    rig.worker.restart()
    assert rig.seen.failed[-1].op == "region"
    assert rig.seen.failed[-1].error.kind == "WorkerCrashed"


def test_a_worker_unavailable_mid_build_fails_it(rig: Rig, sparse: Path) -> None:
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    rig.worker.state = "unavailable"
    rig.run()
    (failed,) = rig.seen.failed
    assert (failed.op, failed.error) == ("overview", WORKER_UNAVAILABLE)
    assert len(rig.tasks) == 0


def test_the_worker_closing_the_file_under_a_build_ends_it_quietly(rig: Rig, sparse: Path) -> None:
    """``Cancelled`` from the worker (its ``CLOSE_FILE``, which BrowseService sends before the
    close or refresh event that bumps the view): the build and its task end, nothing is
    emitted, no failure."""
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    emitted = rig.seen.emitted()
    rig.worker.close_file(str(sparse))
    rig.run()
    assert rig.seen.emitted() == emitted
    assert len(rig.tasks) == 0
    rig.image.rebuild_overview(VIEW)  # Build Overview Again still works on the same file
    rig.run()
    assert rig.seen.updates[-1].phase == "complete"


# ---------------------------------------------------------------------------------- pixels
def test_pixel_values_are_the_stored_ones(rig: Rig, zoo: Path) -> None:
    """``pixelReady`` with the stored value (a NumPy scalar of the stored dtype, an RGB tuple);
    a newer request replaces a pending one; a stale one is dropped."""
    file_id = rig.open_file(zoo)
    request = rig.open(file_id, "/images/large", run=False)
    values = direct(zoo, "/images/large")

    def pixel(index: tuple[int, ...], channels: int = 0, gen: int | None = None) -> PixelRequest:
        g = request.gen if gen is None else gen
        return PixelRequest(VIEW, g, file_id, "/images/large", index, channels, Selector.ABS)

    rig.image.request_pixel(pixel((5, 6)))
    rig.image.request_pixel(pixel((1000, 2000)))
    rig.run()
    (got,) = rig.seen.pixels
    assert got.index == (1000, 2000)
    assert got.value == values[1000, 2000]
    rig.image.request_pixel(pixel((1, 1), gen=request.gen - 1))
    rig.run()
    assert len(rig.seen.pixels) == 1
    rgb = PixelRequest(VIEW, request.gen, file_id, "/images/rgb", (10, 20, 0), 3, Selector.ABS)
    rig.image.request_pixel(rgb)
    rig.run()
    assert rig.seen.pixels[-1].value == tuple(int(v) for v in direct(zoo, "/images/rgb")[10, 20])
    rig.image.request_pixel(pixel((99_999, 0)))
    rig.run()
    assert rig.seen.failed[-1].op == "pixel"


# ---------------------------------------------------------------------------------- files, raise
def test_a_file_closed_during_a_build_bumps_and_stops(rig: Rig, sparse: Path) -> None:
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    (build,) = rig.builds()
    gen = rig.image.generation(VIEW)
    emitted = rig.seen.emitted()
    rig.browse.close_file(file_id)
    assert rig.image.generation(VIEW) == gen + 1
    assert all(r.rid != build.rid for r in rig.worker.pending())
    assert len(rig.tasks) == 0
    rig.run()
    assert rig.seen.emitted() == emitted


def test_a_refreshed_file_bumps_the_image(rig: Rig, sparse: Path) -> None:
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=1)
    gen = rig.image.generation(VIEW)
    emitted = rig.seen.emitted()
    rig.browse.refresh_file(file_id)
    rig.run()
    assert rig.image.generation(VIEW) == gen + 1
    assert rig.seen.emitted() == emitted
    assert len(rig.tasks) == 0


def test_end_raise_drops_the_allowance(rig: Rig, sparse: Path) -> None:
    """An approved raise goes into the build's spec; Stop Raise drops it for later builds and
    releases the raised chunk cache on the I/O thread."""
    file_id = rig.open_file(sparse)
    rig.open(file_id, "/sparse", allowance=64 * MiB, run=False)
    rig.io.run_pending()
    (build,) = rig.builds()
    assert cast(OverviewSpec, build.spec).allow_temporary_budget == 64 * MiB
    rig.image.end_raise(VIEW)
    rig.run()
    assert "image end raise /sparse" in rig.labels()
    rig.image.rebuild_overview(VIEW)
    rig.run()
    assert cast(OverviewSpec, rig.builds()[-1].spec).allow_temporary_budget == 0


def test_shutdown_while_building_releases_everything(
    make: Callable[..., Rig], sparse: Path
) -> None:
    rig = make(io_region_max_bytes=8 * MiB)
    file_id = rig.open_file(sparse)
    request = rig.open(file_id, "/sparse", run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    rig.image.request_region(region_request(request, sparse_box(3), (2, 2)))
    rig.io.run_pending()
    emitted = rig.seen.emitted()
    rig.image.shutdown()
    assert len(rig.tasks) == 0
    assert {r.rid for r in rig.builds() + rig.regions()} <= set(rig.worker.cancelled)
    rig.run()
    assert rig.seen.emitted() == emitted
    rig.image.open(rig.request(file_id, "/sparse", gen=99))
    rig.image.request_region(region_request(request, sparse_box(1), (2, 2)))
    rig.run()
    assert rig.seen.emitted() == emitted


# ---------------------------------------------------------------------------------- real worker
@dataclass
class Live:
    qtbot: QtBot
    image: ImageService
    browse: BrowseService
    worker: WorkerClient
    tasks: TaskRegistry
    seen: Seen

    def open_file(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def open(self, file_id: int, path: Path, dataset: str) -> ImageRequest:
        shape, index = shape_of(path, dataset)
        gen = self.image.bump(VIEW)
        request = ImageRequest(VIEW, gen, file_id, dataset, shape, index, Selector.ABS,
                               OVERVIEW_MAX_PIXELS)  # fmt: skip
        self.image.open(request)
        return request


@pytest.fixture
def make_live(qtbot: QtBot, tmp_path: Path) -> Iterator[Callable[..., Live]]:
    made: list[tuple[Live, StatProbe]] = []

    def make(total: int = 512 * MiB, **kw: Any) -> Live:
        budget = MemoryBudget(total)
        probe = StatProbe(timeout_s=2.0)
        io = IoService(
            lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True
        )
        worker = WorkerClient(budget)
        worker.start()
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        kw.setdefault("partial_ms", 0.0)
        settings = Settings(tmp_path / f"live{len(made)}.ini")
        image = ImageService(io, worker, browse, tasks, budget, settings, **kw)
        seen = Seen()
        seen.connect(image)
        live = Live(qtbot, image, browse, worker, tasks, seen)
        made.append((live, probe))
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        return live

    try:
        yield make
    finally:
        for live, probe in made:
            live.image.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(live.tasks) == 0


def _worker_pid(live: Live) -> int:
    pid = live.worker.pid
    assert pid is not None
    return pid


def test_real_worker_builds_the_sparse_overview(
    make_live: Callable[..., Live], sparse: Path, record_property: Any
) -> None:
    """A spawned worker builds ``/sparse``'s overview at the 256 MiB budget (worker share
    38.4 MiB): partials then the end, equal to the in-process build; its task ended."""
    live = make_live(256 * MiB)
    file_id = live.open_file(sparse)
    t0 = time.perf_counter()
    live.open(file_id, sparse, "/sparse")
    live.qtbot.waitUntil(
        lambda: bool(live.seen.failed) or any(u.done for u in live.seen.updates), timeout=WAIT_MS
    )
    elapsed = (time.perf_counter() - t0) * 1e3
    assert live.seen.failed == []
    (opened,) = live.seen.opened
    assert opened.flow == "worker_build"
    got, offset, stats = overview_of(live.seen)
    want, want_offset, want_stats = build_in_process(sparse, spec_of(opened))
    assert offset == want_offset
    assert same(got, want)
    assert stats == want_stats
    parts = [u.part for u in live.seen.updates if u.part is not None]
    assert {p.pid for p in parts} == {_worker_pid(live)}
    assert len(live.tasks) == 0
    record_property("sparse_overview_worker_ms", round(elapsed, 1))


def test_real_worker_streams_a_sparse_region_by_band(
    make_live: Callable[..., Live], sparse: Path, record_property: Any
) -> None:
    """The smallest budget at which a ``kr = kc = 2`` worker region of ``/sparse`` is served
    (384 MiB: worker share 57.6 MiB; at 256 MiB see the next test): one ``regionPart`` per
    band, every output row once, equal to the I/O route's read, then ``regionReady(route=
    "worker", values=None)``."""
    live = make_live(384 * MiB, io_region_max_bytes=8 * MiB)
    file_id = live.open_file(sparse)
    request = live.open(file_id, sparse, "/sparse")
    live.qtbot.waitUntil(lambda: bool(live.seen.opened), timeout=WAIT_MS)
    live.image.stop_overview(VIEW)
    box = sparse_box(4)
    region = region_request(request, box, (2, 2), seq=3)
    t0 = time.perf_counter()
    live.image.request_region(region)
    live.qtbot.waitUntil(lambda: bool(live.seen.regions) or bool(live.seen.failed), timeout=WAIT_MS)
    elapsed = (time.perf_counter() - t0) * 1e3
    assert live.seen.failed == []
    (result,) = live.seen.regions
    assert (result.route, result.values, result.seq) == ("worker", None, 3)
    parts = live.seen.parts
    band_out = SPARSE_CHUNK // 2
    assert len(parts) == (box[1] - box[0]) // SPARSE_CHUNK  # one per band of 1,024 data rows
    assert all(p.values.shape[0] <= band_out for p in parts)
    shape = reduced_shape(box[1] - box[0], box[3] - box[2], 2, 2)
    want = region_in_process(sparse, region)
    assert same(assemble(parts, shape), cast(Array, want.values))
    record_property("sparse_worker_region_ms", round(elapsed, 1))


def test_real_worker_region_of_sparse_at_256_mib_is_refused_cleanly(
    make_live: Callable[..., Live], sparse: Path
) -> None:
    """At the 256 MiB budget the child (38.4 MiB: its file 12.5 MiB, one 8 MiB gzip chunk read
    priced at 24 MiB) has no room for a region accumulator: ``failed(op="region")`` with the
    ``BudgetExceededError`` (3.4 #4: the controller retries at twice the stride, then draws
    the overview); the worker lives on and serves the next request."""
    live = make_live(256 * MiB, io_region_max_bytes=8 * MiB)
    file_id = live.open_file(sparse)
    request = live.open(file_id, sparse, "/sparse")
    live.qtbot.waitUntil(lambda: bool(live.seen.opened), timeout=WAIT_MS)
    live.image.stop_overview(VIEW)
    pid = _worker_pid(live)
    live.image.request_region(region_request(request, sparse_box(4), (2, 2), seq=1))
    live.qtbot.waitUntil(lambda: bool(live.seen.failed), timeout=WAIT_MS)
    (failed,) = live.seen.failed
    assert (failed.op, failed.error.kind) == ("region", "BudgetExceededError")
    assert live.seen.regions == []
    assert _worker_pid(live) == pid
    live.image.request_region(region_request(request, sparse_box(1), (2, 2), seq=2))
    live.qtbot.waitUntil(lambda: bool(live.seen.regions), timeout=WAIT_MS)
    assert live.seen.regions[-1].route == "io"


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP (POSIX)")
def test_real_worker_restart_and_crash_of_a_build(
    make_live: Callable[..., Live], sparse: Path
) -> None:
    """With the child frozen (``SIGSTOP``) in the middle of a build: a restart answers it
    ``WORKER_RESTARTED`` and the service resubmits it once (a new ``build_id``, its first
    update ``restarted=True``) to the new process, where it completes; a killed child fails the
    next build with ``WorkerCrashed`` and ends its task; a cancel stops a build at once and
    nothing more is emitted."""
    live = make_live(512 * MiB)
    file_id = live.open_file(sparse)
    live.open(file_id, sparse, "/sparse")
    live.qtbot.waitUntil(lambda: bool(live.seen.updates), timeout=WAIT_MS)
    pid = _worker_pid(live)
    os.kill(pid, signal.SIGSTOP)  # the build stays in flight in this process
    first = live.seen.updates[0].build_id
    assert not any(u.done for u in live.seen.updates)
    live.worker.restart()
    live.qtbot.waitUntil(
        lambda: any(u.done for u in live.seen.updates) or bool(live.seen.failed), timeout=WAIT_MS
    )
    assert live.seen.failed == []
    resumed = [u for u in live.seen.updates if u.build_id != first]
    assert resumed
    assert resumed[0].restarted
    assert not any(u.restarted for u in resumed[1:])
    assert resumed[-1].phase == "complete"
    assert _worker_pid(live) != pid
    got, offset, _ = overview_of(live.seen, resumed[-1].build_id)
    want, want_offset, _ = build_in_process(sparse, spec_of(live.seen.opened[-1]))
    assert offset == want_offset
    assert same(got, want)
    assert len(live.tasks) == 0

    live.open(file_id, sparse, "/sparse")
    gen = live.image.generation(VIEW)
    live.qtbot.waitUntil(lambda: any(u.gen == gen for u in live.seen.updates), timeout=WAIT_MS)
    pid = _worker_pid(live)
    os.kill(pid, signal.SIGSTOP)
    assert len(live.tasks) == 1
    os.kill(pid, signal.SIGKILL)
    live.qtbot.waitUntil(lambda: bool(live.seen.failed), timeout=WAIT_MS)
    (failed,) = live.seen.failed
    assert (failed.gen, failed.op, failed.error.kind) == (gen, "overview", "WorkerCrashed")
    assert len(live.tasks) == 0
    live.qtbot.waitUntil(lambda: live.worker.state == "ready", timeout=WAIT_MS)

    live.open(file_id, sparse, "/sparse")
    live.qtbot.waitUntil(lambda: len(live.tasks) == 1, timeout=WAIT_MS)
    live.image.cancel(VIEW)
    assert len(live.tasks) == 0
    emitted = live.seen.emitted()
    live.qtbot.wait(200)
    assert live.seen.emitted() == emitted

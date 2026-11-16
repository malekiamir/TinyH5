"""``FakeImage`` (Milestone 5a contract 4.3, 8.1.2): a structural ``ImagePort`` whose records
follow the real service's flows with synthetic images: block means equal brute force (stored
values, offsets near 2**63, the linear model at 10**10 × 10**6), the build's partials cover
every overview row once, regions route by their estimate (worker regions as ``RegionPart``\\ s),
pixels give the stored value; stop, rebuild, restart, crash, failures, generations, single
flight and the delivery modes."""

from __future__ import annotations

import math
import pickle
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.fakes.image import ARRAY_MAX_ELEMENTS, FakeImage, Linear, build_label
from tests.services.plain import assert_plain
from tinyh5.core import imaging
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.stats import Moments
from tinyh5.services.image_types import (
    IMAGE_VIEW,
    ImageFailed,
    ImageOpened,
    ImageRequest,
    ImageShape,
    ImageUpdate,
    PixelRequest,
    PixelValue,
    RegionPart,
    RegionRequest,
    RegionResult,
    image_shape,
)
from tinyh5.services.ports import ImagePort
from tinyh5.services.requests import ViewKey
from tinyh5.services.tasks import TaskRegistry

pytestmark = pytest.mark.gui

VIEW: ViewKey = IMAGE_VIEW
REGION_VIEW: ViewKey = ("image-region", 0)
FILE = 1


@dataclass
class Seen:
    opened: list[ImageOpened] = field(default_factory=list)
    updates: list[ImageUpdate] = field(default_factory=list)
    parts: list[RegionPart] = field(default_factory=list)
    regions: list[RegionResult] = field(default_factory=list)
    pixels: list[PixelValue] = field(default_factory=list)
    failed: list[ImageFailed] = field(default_factory=list)

    def all(self) -> list[object]:
        return [*self.opened, *self.updates, *self.parts, *self.regions, *self.pixels, *self.failed]


def _keep(into: list[Any], value: object) -> None:
    assert_plain(value, max_items=None)
    pickle.loads(pickle.dumps(value))  # noqa: S301  (our own payload)
    into.append(value)


@pytest.fixture
def tasks(qapp: Any) -> Iterator[TaskRegistry]:
    del qapp
    registry = TaskRegistry()
    yield registry
    registry.deleteLater()


def _fake(tasks: TaskRegistry | None = None, **kw: Any) -> tuple[FakeImage, Seen]:
    kw.setdefault("delay_ms", None)
    fake = FakeImage(tasks=tasks, **kw)
    seen = Seen()
    fake.opened.connect(lambda v: _keep(seen.opened, v))
    fake.updated.connect(lambda v: _keep(seen.updates, v))
    fake.regionPart.connect(lambda v: _keep(seen.parts, v))
    fake.regionReady.connect(lambda v: _keep(seen.regions, v))
    fake.pixelReady.connect(lambda v: _keep(seen.pixels, v))
    fake.failed.connect(lambda v: _keep(seen.failed, v))
    return fake, seen


def _shape(fake: FakeImage, path: str) -> ImageShape:
    found = image_shape(fake.info(FILE, path))
    assert isinstance(found, ImageShape)
    return found


def _open(
    fake: FakeImage,
    path: str,
    *,
    index: tuple[int, ...] | None = None,
    part: Selector = Selector.ABS,
    max_pixels: int = imaging.OVERVIEW_MAX_PIXELS,
    gen: int | None = None,
) -> ImageRequest:
    shape = _shape(fake, path)
    ndim = len(fake.info(FILE, path).shape or ())
    request = ImageRequest(
        VIEW,
        fake.bump(VIEW) if gen is None else gen,
        FILE,
        path,
        shape,
        index if index is not None else (0,) * ndim,
        part,
        max_pixels,
    )
    fake.open(request)
    return request


def _last[T](items: list[T]) -> T:
    """The last item, read through a call (no narrowing between assertions)."""
    return items[-1]


def _brute(plane: np.ndarray[Any, Any], kr: int, kc: int) -> np.ndarray[Any, Any]:
    """Means of the finite values of each block (NaN where none), float64."""
    rows, cols = plane.shape[:2]
    out = np.full((-(-rows // kr), -(-cols // kc)), np.nan)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            block = plane[i * kr : (i + 1) * kr, j * kc : (j + 1) * kc].astype(np.float64)
            good = block[np.isfinite(block)]
            if good.size:
                out[i, j] = good.mean()
    return out


def _overview(seen: Seen) -> np.ndarray[Any, Any]:
    """The overview the updates built: every row exactly once."""
    opened = seen.opened[-1]
    parts = [u.part for u in seen.updates if u.part is not None]
    done = [u.done for u in seen.updates if u.done is not None]
    assert len(done) == 1
    parts += list(done[0].parts)
    rows = sum(p.values.shape[0] for p in parts)
    covered = sorted(r for p in parts for r in range(p.row0, p.row0 + p.values.shape[0]))
    assert covered == list(range(rows))
    first = parts[0].values
    out = np.zeros((rows, *first.shape[1:]), dtype=first.dtype)
    for p in parts:
        out[p.row0 : p.row0 + p.values.shape[0]] = p.values
        assert p.offset == parts[0].offset
    fr, _ = opened.factors
    assert rows == -(-opened.rows // fr)
    return out


# ---------------------------------------------------------------------------------- the port
def test_the_fake_is_an_image_port(tasks: TaskRegistry) -> None:
    fake, _ = _fake(tasks)
    port: ImagePort = fake  # the type checker verifies the protocol
    names = [n for n in vars(ImagePort) if not n.startswith("_")]
    for name in names:
        assert hasattr(fake, name), name
    for signal in ("opened", "updated", "regionPart", "regionReady", "pixelReady", "failed"):
        assert hasattr(fake, signal)
    assert port.worker_available()
    assert build_label("gray") == "Building image overview of gray"
    assert len(build_label("x" * 300)) == 120


# ---------------------------------------------------------------------------------- flows
def test_a_small_gray_image_builds_its_overview_on_the_io_thread(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    rng = np.random.default_rng(5)
    values = rng.normal(size=(300, 200)).astype(np.float32)
    values[5, 7] = np.nan
    values[9, 9] = np.inf
    fake.add_image(FILE, "/gray", shape=(300, 200), dtype="f4", values=values)
    _open(fake, "/gray", max_pixels=64 * 50)
    (opened,) = seen.opened
    assert (opened.flow, opened.rows, opened.cols, opened.channels) == ("io_build", 300, 200, 0)
    assert opened.square
    fr, fc = opened.factors
    assert (fr, fc) == imaging.overview_factors(300, 200, 64 * 50, square=True)
    assert opened.overview is None
    assert opened.offset == 0
    phases = [u.phase for u in seen.updates]
    assert phases == ["building", "building", "complete"]
    assert all(u.build_id == seen.updates[0].build_id for u in seen.updates)
    overview = _overview(seen)
    assert overview.dtype == np.float32
    assert np.allclose(overview, _brute(values, fr, fc), equal_nan=True, rtol=1e-6)
    done = seen.updates[-1].done
    assert done is not None
    moments = Moments()
    moments.update(values.reshape(-1))
    want = moments.result(rows=300 * 200, exact=True)
    assert done.stats == want
    assert done.stats.n_posinf == 1
    assert all(not u.part.stats.exact for u in seen.updates if u.part is not None)
    assert len(tasks) == 0  # no task for an I/O build
    assert seen.failed == []


def test_int64_times_keep_their_variation_through_the_offset(tasks: TaskRegistry) -> None:
    """int64 values near 1.7e18: the offset is the first value, residuals are exact, a 1:1
    region equals the stored values minus the offset, and a pixel is the stored int."""
    fake, seen = _fake(tasks)
    base = 1_700_000_000_000_000_000
    values = base + np.arange(128 * 96, dtype=np.int64).reshape(128, 96)
    fake.add_image(FILE, "/ns", shape=(128, 96), dtype="i8", values=values)
    _open(fake, "/ns")
    offset = seen.updates[-1].done.parts[0].offset  # type: ignore[union-attr]
    assert offset == base
    shape = _shape(fake, "/ns")
    fake.request_region(
        RegionRequest(
            REGION_VIEW,
            0,
            1,
            FILE,
            "/ns",
            shape,
            (0, 0),
            Selector.ABS,
            10,
            20,
            30,
            50,
            1,
            1,
            offset,
        )
    )
    (region,) = seen.regions
    assert region.route == "io"
    assert region.values is not None
    assert np.array_equal(region.values, (values[10:20, 30:50] - base).astype(np.float32))
    fake.request_pixel(PixelRequest(VIEW, 1, FILE, "/ns", (100, 3), 0, Selector.ABS))
    (pixel,) = seen.pixels
    assert pixel.value == base + 100 * 96 + 3
    assert isinstance(pixel.value, int)


def test_a_huge_linear_image_builds_in_the_worker_and_routes_regions(
    tasks: TaskRegistry, qtbot: QtBot
) -> None:
    """``/grid_1e10x1e6``'s size: stretched factors, a worker build with its task, block means
    and statistics by arithmetic; regions route io / worker (``RegionPart``\\ s) / overview."""
    fake, seen = _fake(tasks)
    lin = Linear(base=5, per_row=3, per_col=7, per_slice=0)
    rows, cols = 10**10, 10**6
    fake.add_image(FILE, "/grid", shape=(rows, cols), dtype="i8", chunks=(1024, 1024), linear=lin)
    _open(fake, "/grid")
    (opened,) = seen.opened
    assert opened.flow == "worker_build"
    assert not opened.square
    assert opened.factors == imaging.overview_factors(rows, cols, square=False)
    fr, fc = opened.factors
    overview = _overview(seen)
    orows, ocols = imaging.reduced_shape(rows, cols, fr, fc)
    assert overview.shape == (orows, ocols)
    for i, j in ((0, 0), (orows - 1, ocols - 1), (orows // 2, 17)):
        r0, r1 = i * fr, min((i + 1) * fr, rows)
        c0, c1 = j * fc, min((j + 1) * fc, cols)
        want = 5 + 3 * (r0 + r1 - 1) / 2 + 7 * (c0 + c1 - 1) / 2
        offset = seen.updates[-1].done.parts[0].offset  # type: ignore[union-attr]
        assert overview[i, j] == np.float32(want - offset)
    done = seen.updates[-1].done
    assert done is not None
    stats = done.stats
    assert (stats.min, stats.max) == (5, 5 + 3 * (rows - 1) + 7 * (cols - 1))
    assert isinstance(stats.max, int)
    assert stats.mean == pytest.approx(5 + 3 * (rows - 1) / 2 + 7 * (cols - 1) / 2)
    assert stats.std == pytest.approx(math.sqrt((9 * (rows**2 - 1) + 49 * (cols**2 - 1)) / 12))
    assert len(tasks) == 0  # the build's task ended with it
    assert all(u.part.pid == fake.worker_pid for u in seen.updates if u.part is not None)

    shape = _shape(fake, "/grid")

    def region(seq: int, r1: int, c1: int, k: int) -> None:
        fake.request_region(
            RegionRequest(
                REGION_VIEW,
                0,
                seq,
                FILE,
                "/grid",
                shape,
                (0, 0),
                Selector.ABS,
                0,
                r1,
                0,
                c1,
                k,
                k,
                None,
            )
        )

    region(1, 1000, 1000, 2)  # 8 MB: I/O
    region(2, 4000, 4000, 4)  # 128 MB: worker
    region(3, 100_000, 100_000, 64)  # 80 GB: the overview
    io_result, worker_result, too_big = seen.regions
    assert (io_result.route, worker_result.route, too_big.route) == ("io", "worker", "overview")
    assert io_result.values is not None
    assert io_result.values.shape == (500, 500)
    assert io_result.offset == 5
    assert io_result.values[0, 0] == np.float32(3 * 0.5 + 7 * 0.5)
    assert worker_result.values is None
    assert too_big.values is None
    assert [p.seq for p in seen.parts] == [2, 2]
    rows_seen = sorted(r for p in seen.parts for r in range(p.row0, p.row0 + p.values.shape[0]))
    assert rows_seen == list(range(1000))
    fake.request_pixel(PixelRequest(VIEW, 1, FILE, "/grid", (rows - 1, cols - 1), 0, Selector.ABS))
    assert seen.pixels[-1].value == 5 + 3 * (rows - 1) + 7 * (cols - 1)


def test_the_worker_builds_task_tracks_progress_and_cancels_as_a_stop(
    tasks: TaskRegistry,
) -> None:
    fake, seen = _fake(tasks, delay_ms=0)
    fake.paused = True
    fake.add_image(FILE, "/big", shape=(10**6, 10**4), dtype="f8", linear=Linear())
    _open(fake, "/big")
    fake.deliver(2)  # the open, the first partial
    assert seen.opened[0].flow == "worker_build"
    (task,) = tasks._tasks.values()
    assert task.label == "Building image overview of big"
    assert task.progress is not None
    assert task.progress > 0
    tasks.cancel(task.task_id)
    fake.resume()
    assert [u.phase for u in seen.updates] == ["building", "stopped"]
    assert len(tasks) == 0


def test_rgb_and_stack_images(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    fake.add_image(FILE, "/rgb", shape=(96, 80, 3), dtype="u1")
    _open(fake, "/rgb")
    (opened,) = seen.opened
    assert (opened.shape.kind, opened.channels) == ("rgb", 3)
    overview = _overview(seen)
    assert overview.dtype == np.uint8
    assert overview.shape == (96, 80, 3)
    rows, cols = np.indices((96, 80))
    assert np.array_equal(overview[..., 2], ((rows + 2 * cols + 170) % 256).astype(np.uint8))
    stats = seen.updates[-1].done.stats  # type: ignore[union-attr]
    assert (stats.n_finite, stats.min, stats.mean) == (96 * 80, None, None)
    fake.request_pixel(PixelRequest(VIEW, 1, FILE, "/rgb", (4, 5, 0), 3, Selector.ABS))
    assert seen.pixels[-1].value == (14, 99, 184)

    fake.add_image(FILE, "/stack", shape=(4, 64, 70), dtype="i2")
    for k in (0, 3):
        seen.updates.clear()
        _open(fake, "/stack", index=(k, 0, 0))
        overview = _overview(seen)
        assert overview[0, 0] == np.float32(1000 * k)
    fake.request_pixel(
        PixelRequest(VIEW, fake.generation(VIEW), FILE, "/stack", (2, 3, 4), 0, Selector.ABS)
    )
    assert _last(seen.pixels).value == 2000 + 3 + 8


def test_constant_and_detail_only_flows(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    fake.add_image(FILE, "/const", shape=(200, 300), dtype="f8", flow="constant")
    _open(fake, "/const")
    (opened,) = seen.opened
    assert opened.flow == "constant"
    assert opened.overview is not None
    assert opened.stats is not None
    assert opened.stats.exact
    assert seen.updates == []

    fake.set_worker_available(False)
    assert not fake.worker_available()
    fake.add_image(FILE, "/big", shape=(10**6, 10**4), dtype="f8", linear=Linear())
    _open(fake, "/big")
    assert seen.opened[-1].flow == "detail_only"
    assert seen.updates == []


def test_complex_parts_follow_the_request(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    values = (np.arange(64 * 64) + 1j * np.arange(64 * 64)).reshape(64, 64).astype("c16")
    fake.add_image(FILE, "/c", shape=(64, 64), dtype="c16", values=values)
    _open(fake, "/c", part=Selector.IMAG)
    assert np.allclose(_overview(seen), values.imag - seen.updates[-1].done.parts[0].offset)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------------- control
def test_stop_and_rebuild(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks, delay_ms=0)
    fake.paused = True
    fake.add_image(FILE, "/g", shape=(256, 256), dtype="f4")
    _open(fake, "/g")
    fake.deliver(2)
    fake.stop_overview(VIEW)
    fake.resume()
    assert [u.phase for u in seen.updates] == ["building", "stopped"]
    first = seen.updates[0].build_id
    fake.rebuild_overview(VIEW)
    fake.resume()
    phases = [u.phase for u in seen.updates[2:]]
    assert phases == ["building", "building", "complete"]
    assert {u.build_id for u in seen.updates[2:]} == {first + 1}


def test_restart_once_then_a_crash(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    fake.add_image(FILE, "/big", shape=(10**6, 10**4), dtype="f8", linear=Linear())
    fake.restart_build(after=1)
    _open(fake, "/big")
    ids = [u.build_id for u in seen.updates]
    assert ids[0] != ids[1]
    assert [u.restarted for u in seen.updates] == [False, True, False, False]
    assert seen.updates[-1].phase == "complete"

    seen.updates.clear()
    fake.restart_build(after=0)
    fake.restart_build(after=0)  # the resubmission restarts too: a crash
    _open(fake, "/big")
    assert seen.updates == []
    (failed,) = seen.failed
    assert (failed.op, failed.error.kind) == ("overview", "WorkerCrashed")
    assert len(tasks) == 0


def test_crash_and_unavailable_fail_worker_builds(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks, delay_ms=0)
    fake.paused = True
    fake.add_image(FILE, "/big", shape=(10**6, 10**4), dtype="f8", linear=Linear())
    _open(fake, "/big")
    fake.deliver(2)
    pid = fake.worker_pid
    fake.crash_worker()
    assert fake.worker_pid == pid + 1
    (failed,) = seen.failed
    assert (failed.op, failed.error.kind) == ("overview", "WorkerCrashed")
    fake.resume()
    _open(fake, "/big")
    fake.deliver(2)
    fake.set_worker_available(False)
    assert seen.failed[-1].error.kind == "WorkerUnavailable"
    assert len(tasks) == 0


def test_injected_failures(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    fake.add_image(FILE, "/g", shape=(128, 128), dtype="f4")
    fake.fail("open")
    _open(fake, "/g")
    assert [(f.op, f.error.kind) for f in seen.failed] == [("open", "CorruptFileError")]
    fake.fail("overview", after=1)
    _open(fake, "/g")
    assert [u.phase for u in seen.updates] == ["building"]
    assert seen.failed[-1].op == "overview"
    refusal = BudgetExceededError(1 << 30, 0, account="plot_buffers")
    fake.fail("region", refusal)
    shape = _shape(fake, "/g")
    fake.request_region(
        RegionRequest(
            REGION_VIEW, 0, 1, FILE, "/g", shape, (0, 0), Selector.ABS, 0, 64, 0, 64, 2, 2, None
        )
    )
    assert (seen.failed[-1].op, seen.failed[-1].error.kind) == ("region", "BudgetExceededError")
    fake.fail("pixel")
    fake.request_pixel(
        PixelRequest(VIEW, fake.generation(VIEW), FILE, "/g", (1, 1), 0, Selector.ABS)
    )
    assert _last(seen.failed).op == "pixel"
    _open(fake, "/g")
    assert seen.updates[-1].phase == "complete"


def test_a_changed_shape_is_a_changed_file(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks)
    fake.add_image(FILE, "/g", shape=(128, 128), dtype="f4")
    request = ImageRequest(
        VIEW,
        fake.bump(VIEW),
        FILE,
        "/g",
        ImageShape("stack", 1, 2, None, (0,)),
        (0, 0),
        Selector.ABS,
        1 << 20,
    )
    fake.open(request)
    (failed,) = seen.failed
    assert (failed.op, failed.error.kind) == ("open", "FileChangedError")


# ---------------------------------------------------------------------------------- generations
def test_generations_and_single_flight(tasks: TaskRegistry) -> None:
    fake, seen = _fake(tasks, delay_ms=0)
    fake.paused = True
    fake.add_image(FILE, "/g", shape=(128, 128), dtype="f4")
    old = _open(fake, "/g")
    fake.bump(VIEW)
    fake.resume()
    assert seen.all() == []  # stale: dropped
    fake.open(old)  # an older generation: dropped unanswered
    fake.resume()
    assert seen.all() == []
    fake.paused = True
    _open(fake, "/g")
    fake.resume()
    assert seen.updates[-1].phase == "complete"

    fake.paused = True
    shape = _shape(fake, "/g")
    for seq in (1, 2, 3):
        fake.request_region(
            RegionRequest(
                REGION_VIEW,
                0,
                seq,
                FILE,
                "/g",
                shape,
                (0, 0),
                Selector.ABS,
                0,
                64,
                0,
                64,
                1,
                1,
                None,
            )
        )
    fake.resume()
    assert [r.seq for r in seen.regions] == [3]
    fake.cancel(VIEW)
    assert fake.pending() == 0


def test_delivery_waits_for_the_event_loop_with_a_delay(tasks: TaskRegistry, qtbot: QtBot) -> None:
    fake, seen = _fake(tasks, delay_ms=0)
    fake.add_image(FILE, "/g", shape=(128, 128), dtype="f4")
    _open(fake, "/g")
    assert seen.all() == []  # never inside the call
    qtbot.waitUntil(lambda: bool(seen.updates) and seen.updates[-1].phase == "complete")
    fake.shutdown()
    _open(fake, "/g")
    qtbot.wait(20)
    assert len(seen.opened) == 1
    assert fake.calls("open")


def test_add_image_checks() -> None:
    fake = FakeImage()
    with pytest.raises(ValueError, match="shape"):
        fake.add_image(FILE, "/x", shape=(64, 64), values=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="colour image needs its values"):
        fake.add_image(FILE, "/rgb", shape=(4096, 4096, 3), dtype="u1")
    assert ARRAY_MAX_ELEMENTS == 1 << 22
    fake.deleteLater()

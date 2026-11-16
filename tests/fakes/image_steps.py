"""Step handlers on ``image_scan`` for ``FakeWorker`` (Milestone 5a contract 3.3, 3.4, 3.7).

``FakeWorker(step_jobs=image_steps.handlers())`` runs ``WOp.IMAGE_OVERVIEW`` and
``WOp.IMAGE_REGION`` as the child's ``worker_main`` does:

* :func:`overview_handler`: the dataset's column spec (its convention attributes read in full,
  as the child may: ``plot_steps.column_specs_of``) and the plane's written tiles
  (``Slicer.plane_tiles`` with the colour dimension of an RGB image), ``image_scan.plan_overview``
  on the fake process's Slicer and file handle, then one ``overview_step`` per step with
  ``check()`` before every read; the plan's step and every later one yield ``overview_part``
  (``None`` when nothing is due); the reply is ``overview_done``.
* :func:`region_handler`: ``image_scan.plan_region`` on the worker route (``keep_rows=False``),
  one ``region_step`` per step, each followed by ``region_part`` (one band at most), then the
  rows still waiting one band per step; the reply is ``region_result(route="worker")``.

Both close their state in the generator's ``finally``. :data:`REGIONS` records, per rid, what
each region held at most (tests check that a worker region never holds more than one band).
Thread: UI (the fake runs its jobs there).
"""

from __future__ import annotations

import time
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field

from tests.fakes.plot_steps import column_specs_of
from tests.fakes.worker import StepHandler, StepJob
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.slicer import PlaneTiles, Slicer
from tinyh5.services import image_scan as isc
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.image_types import ImageShape, OverviewSpec, RegionPart, RegionRequest
from tinyh5.services.worker_protocol import WOp, WRequest

__all__ = [
    "REGIONS",
    "RegionTrace",
    "handlers",
    "image_inputs",
    "overview_handler",
    "region_handler",
]


@dataclass
class RegionTrace:
    """What one worker region did: its parts' rows, the finished rows it held at most before
    handing one out, its largest band accumulator and the bytes it reserved at most."""

    rows: list[tuple[int, int]] = field(default_factory=list)  #: (row0, rows) per part
    max_pending_bytes: int = 0  #: finished rows held (bytes) before a part was taken
    max_acc_pixels: int = 0
    max_reserved: int = 0  #: the state's read_scratch lease at most
    band_rows: int = 0  #: output rows of one band


#: The trace of every IMAGE_REGION request, by rid.
REGIONS: dict[int, RegionTrace] = {}


def image_inputs(
    slicer: Slicer, handle: FileHandle, path: str, shape: ImageShape, index: tuple[int, ...]
) -> tuple[ColumnSpec, PlaneTiles | None]:
    """The dataset's one column spec and the written tiles of its plane at ``index``."""
    columns = column_specs_of(handle, slicer, path)
    tiles = slicer.plane_tiles(
        handle, path, dims=(shape.row_dim, shape.col_dim), index=index,
        channel_dim=shape.channel_dim,
    )  # fmt: skip
    return columns[0], tiles


def overview_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.IMAGE_OVERVIEW`` as ``worker_main`` runs it (module docstring)."""
    spec = request.spec
    if not isinstance(spec, OverviewSpec):
        raise TypeError(f"an IMAGE_OVERVIEW carries an OverviewSpec, not {type(spec).__name__}")
    job.check()
    slicer = job.slicer
    handle = job.handle()
    column, tiles = image_inputs(slicer, handle, spec.path, spec.shape, spec.index)
    state = isc.plan_overview(slicer, handle, spec, column=column, tiles=tiles)
    try:
        yield isc.overview_part(state, now=time.monotonic())
        while isc.overview_step(state, slicer, job.handle(), check=job.check):
            yield isc.overview_part(state, now=time.monotonic())
        return isc.overview_done(state)
    finally:
        isc.close_overview(state)


def region_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.IMAGE_REGION`` as ``worker_main`` runs it (module docstring)."""
    spec = request.spec
    if not isinstance(spec, RegionRequest):
        raise TypeError(f"an IMAGE_REGION carries a RegionRequest, not {type(spec).__name__}")
    job.check()
    slicer = job.slicer
    handle = job.handle()
    column, tiles = image_inputs(slicer, handle, spec.path, spec.shape, spec.index)
    trace = REGIONS[request.rid] = RegionTrace()
    state = isc.plan_region(slicer, handle, spec, column=column, tiles=tiles, keep_rows=False)
    trace.band_rows = isc._band_out_rows(state.build)

    def take() -> RegionPart | None:
        build = state.build
        trace.max_pending_bytes = max(trace.max_pending_bytes, build.pending_bytes)
        trace.max_acc_pixels = max(trace.max_acc_pixels, state.max_acc_pixels)
        trace.max_reserved = max(trace.max_reserved, build.lease.nbytes)
        part = isc.region_part(state)
        if part is not None:
            trace.rows.append((part.row0, int(part.values.shape[0])))
        return part

    try:
        yield take()
        while isc.region_step(state, slicer, job.handle(), check=job.check):
            yield take()
        while (part := take()) is not None:
            yield part
        return isc.region_result(state, route="worker")
    finally:
        isc.close_region(state)


def handlers() -> Mapping[WOp, StepHandler]:
    """``FakeWorker(step_jobs=handlers())``: the image's two step jobs."""
    return {WOp.IMAGE_OVERVIEW: overview_handler, WOp.IMAGE_REGION: region_handler}

"""Jobs of the Image tab on the interactive I/O thread (Qt-free; Milestone 5a contract 4.2.3,
3.3, 3.4).

``ImageService`` submits these to the ``IoService`` as ``functools.partial(job, **plain)``; each
runs on the I/O thread as ``job(ctx, token)`` and returns plain records of ``image_types``
(rule 47, M4 rule 21: no h5py object, file handle or exception leaves this thread). Values are
read through the I/O context's one :class:`~tinyh5.core.slicer.Slicer`.

* :func:`job_image_open` (VISIBLE, key ``("image-open", view)``): the dataset's NodeInfo again,
  its :class:`~tinyh5.services.image_types.ImageShape` re-derived (another layout raises
  :class:`~tinyh5.core.errors.FileChangedError`, M3's text), its column spec
  (``grid_jobs.describe_columns``) and axis, the plane's written tiles
  (``Slicer.plane_tiles``), the whole plane's decode estimate, square or stretched pixels and
  the overview factors, and the flow of 3.3: ``"constant"`` (no written tile and a defined
  fill: the overview and exact statistics by arithmetic, nothing read), ``"io_build"`` (decode
  at most ``io_build_max_bytes``) or ``"worker_build"`` (``ImageService`` makes it
  ``"detail_only"`` when the worker is unavailable). A one-pixel ``Slicer.plan`` (no value
  read) raises unavailable filters and chunks larger than the budget at the open.
* :func:`job_image_overview` (VISIBLE, key ``("image-overview", view)``): ``image_scan``'s
  overview build, ``Continue(OverviewPart | None, next)`` after the step that ends each
  :data:`IMAGE_SLICE_MS` slice (one part per slice, forced), :class:`OverviewDone` at the end.
* :func:`job_image_region` (VISIBLE, key ``("image-region", view)``): routing by the region's
  decode estimate (written tiles only): at most ``io_max_bytes`` reads it here banded as an
  overview (``Continue(None, next)`` per step, ``RegionResult(route="io")``); else, at once,
  ``RegionResult(values=None, route="worker")`` up to ``worker_max_bytes`` and ``"overview"``
  above (3.4 #4).
* :func:`job_image_pixel` (VISIBLE, key ``("image-pixel", view)``): one pixel's stored value
  through the BlockCache (one chunk decode at most).

Column descriptions are kept per I/O context and file version (``FileKey``) for the overview,
region and pixel jobs, so a zoom does not read the dataset's attributes again; the open
describes the dataset afresh.

Continuations hold no generator, h5py object or reference cycle (M4 rule 42): an overview or
region continuation holds its ``image_scan`` state (arrays, offsets and a lease); a dropped one
is freed by reference counting and its lease returned. A failing or cancelled slice closes its
state before the error propagates.

Thread: I/O (every job).
"""

from __future__ import annotations

import functools
import math
import time
import weakref
from collections import OrderedDict
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from tinyh5.core import stats as st
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import FileChangedError, SelectionError
from tinyh5.core.filehandle import FileHandle, FileKey
from tinyh5.core.imaging import (
    SQUARE_MAX_ASPECT,
    exact_in_float32,
    overview_factors,
    reduced_shape,
)
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.slicer import PlaneTiles, ReadRequest
from tinyh5.core.util import MiB, measure_graph_bytes
from tinyh5.services import image_scan as isc
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.grid_jobs import DatasetColumns, describe_columns
from tinyh5.services.image_types import (
    ImageFlow,
    ImageOpened,
    ImageRequest,
    ImageShape,
    OverviewDone,
    OverviewSpec,
    PixelRequest,
    PixelValue,
    RegionRequest,
    RegionResult,
    image_shape,
)
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_axes import agg_dtype_for, axis_for, numeric_block
from tinyh5.services.plot_jobs import vds_missing_text
from tinyh5.services.requests import CancelToken, Continue

__all__ = [
    "IMAGE_IO_BUILD_MAX_BYTES",
    "IMAGE_IO_REGION_MAX_BYTES",
    "IMAGE_SLICE_MS",
    "IMAGE_WORKER_REGION_MAX_BYTES",
    "job_image_open",
    "job_image_overview",
    "job_image_pixel",
    "job_image_region",
]

#: Overviews decoding at most this are built on the I/O thread (= plot ``IO_SCAN_MAX_BYTES``;
#: ``/images/large`` decodes 4 MiB) [IM3].
IMAGE_IO_BUILD_MAX_BYTES: Final = 48 * MiB
#: Regions decoding at most this are read on the I/O thread (= plot
#: ``RAW_VIEW_IO_MAX_BYTES``; one slice is at most one chunk + 20 ms) [IM4].
IMAGE_IO_REGION_MAX_BYTES: Final = 24 * MiB
#: Regions decoding at most this are read by the worker (= plot ``WORKER_RAW_MAX_BYTES``)
#: [IM4]; larger ones are drawn from the overview.
IMAGE_WORKER_REGION_MAX_BYTES: Final = 256 * MiB
#: One I/O slice of an overview build (``Continue`` after the step that ends it).
IMAGE_SLICE_MS: Final = 20.0

#: Column descriptions kept per context.
_DESCRIBED_MAX: Final = 16

type _MemoKey = tuple[FileKey, str]

_MEMOS: weakref.WeakKeyDictionary[IoContext, OrderedDict[_MemoKey, DatasetColumns]] = (
    weakref.WeakKeyDictionary()
)


# ------------------------------------------------------------------------------ helpers
def _described(
    ctx: IoContext, handle: FileHandle, path: str, token: CancelToken, *, fresh: bool = False
) -> DatasetColumns:
    """``describe_columns`` of the dataset, kept per context and file version (``fresh``:
    described again)."""
    memo = _MEMOS.get(ctx)
    if memo is None:
        memo = _MEMOS[ctx] = OrderedDict()
    live = {ctx.handle(file_id).key for file_id in ctx.file_ids()}
    for stale in [k for k in memo if k[0] not in live]:  # closed or refreshed files
        del memo[stale]
    key = (handle.key, normalize_path(path))
    found = memo.get(key)
    if found is not None and not fresh:
        memo.move_to_end(key)
        return found
    described = describe_columns(ctx, handle, path, token)
    memo[key] = described
    memo.move_to_end(key)
    while len(memo) > _DESCRIBED_MAX:
        memo.popitem(last=False)
    return described


def _column(described: DatasetColumns) -> ColumnSpec:
    """The image's one column spec (a numeric dataset has exactly one)."""
    if not described.columns:
        raise SelectionError(f"'{described.info.path}' has no values to show as an image")
    return described.columns[0]


def _same_layout(derived: ImageShape | str | None, shape: ImageShape, info: NodeInfo) -> bool:
    """Whether the dataset still qualifies as ``shape`` describes it: the same kind, and for
    stacks a plane and sliders that cover every dimension (the user may pick other plane
    dimensions); gray and colour images exactly as derived."""
    if not isinstance(derived, ImageShape) or derived.kind != shape.kind:
        return False
    if shape.kind != "stack":
        return derived == shape
    ndim = len(info.shape or ())
    dims = sorted((shape.row_dim, shape.col_dim, *shape.slider_dims))
    return shape.channel_dim is None and dims == list(range(ndim))


def _changed(handle: FileHandle, info: NodeInfo, detail: str) -> FileChangedError:
    return FileChangedError(handle.path, where=info.path, detail=detail)


def _plane_tiles(
    ctx: IoContext, handle: FileHandle, info: NodeInfo, shape: ImageShape, index: tuple[int, ...]
) -> PlaneTiles | None:
    return ctx.slicer.plane_tiles(
        handle,
        info.path,
        dims=(shape.row_dim, shape.col_dim),
        index=index,
        channel_dim=shape.channel_dim,
    )


def _extents(info: NodeInfo, shape: ImageShape) -> tuple[int, int, int]:
    dims = info.shape
    if not dims or max(shape.row_dim, shape.col_dim, shape.channel_dim or 0) >= len(dims):
        raise SelectionError(f"the image's dimensions do not fit '{info.path}'")
    channels = int(dims[shape.channel_dim]) if shape.channel_dim is not None else 0
    return int(dims[shape.row_dim]), int(dims[shape.col_dim]), channels


def _warnings(info: NodeInfo) -> tuple[str, ...]:
    out: list[str] = []
    if info.missing_source_count > 0:
        out.append(vds_missing_text(info.missing_source_count))
    dti = info.dtype_info
    if dti is not None and dti.conversion_note:
        out.append(dti.conversion_note)
    return tuple(out)


def _constant(
    tiles: PlaneTiles,
    column: ColumnSpec,
    part: Selector,
    *,
    extents: tuple[int, int, int],
    factors: tuple[int, int],
) -> tuple[NDArray[Any], int | float, st.ColumnStats]:
    """Flow ``"constant"``: the complete overview (residual 0 of the fill; NaN for a fill that
    is not finite), its offset and the plane's exact statistics, by arithmetic."""
    rows, cols, channels = extents
    out_rows, out_cols = reduced_shape(rows, cols, *factors)
    pixels = rows * cols
    fill = tiles.fill
    if channels:
        value = int(np.asarray(fill).reshape(-1)[0]) if fill is not None else 0
        overview_rgb = np.full((out_rows, out_cols, channels), value, dtype=np.uint8)
        stats = st.ColumnStats(pixels, pixels, pixels, 0, 0, 0, None, None, None, None, True)
        return overview_rgb, 0, stats
    agg = numeric_block(np.asarray(fill).reshape(1), column, part).reshape(-1)[0]
    moments = st.Moments()
    moments.update_constant(pixels, agg)
    stats = moments.result(rows=pixels, exact=True)
    item: object = agg.item()
    number: int | float | None = None
    if isinstance(item, (bool, int)):
        number = int(item)
    elif isinstance(item, float) and math.isfinite(item):
        number = item
    if number is None:
        overview = np.full((out_rows, out_cols), np.nan, dtype=np.float32)
        return overview, 0, stats
    if exact_in_float32(agg_dtype_for(column, part)):
        overview = np.full((out_rows, out_cols), float(number), dtype=np.float32)
        return overview, 0, stats
    overview = np.zeros((out_rows, out_cols), dtype=np.float32)
    return overview, number, stats


def _one_pixel(shape: ImageShape, index: tuple[int, ...], ndim: int) -> tuple[int | slice, ...]:
    sel: list[int | slice] = []
    for d in range(ndim):
        if d in (shape.row_dim, shape.col_dim) or d == shape.channel_dim:
            sel.append(slice(0, 1))
        else:
            sel.append(index[d])
    return tuple(sel)


# ------------------------------------------------------------------------------ open
def job_image_open(
    ctx: IoContext,
    token: CancelToken,
    *,
    request: ImageRequest,
    io_build_max_bytes: int = IMAGE_IO_BUILD_MAX_BYTES,
) -> ImageOpened:
    """Everything an image needs before its overview (3.3): see the module docstring. Raises
    as the plot's open does: :class:`~tinyh5.core.errors.ObjectNotFoundError` for a path that
    is not a dataset, :class:`~tinyh5.core.errors.FileChangedError` when the dataset no longer
    has ``request.shape``'s layout, filter, chunk-size and budget errors of the one-pixel plan,
    :class:`~tinyh5.core.errors.SelectionError` for an index outside the dataset. It never
    reads values; the ``"constant"`` flow reads nothing at all."""
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    token.check()
    described = _described(ctx, handle, request.path, token, fresh=True)
    info = described.info
    shape = request.shape
    derived = image_shape(info)
    if not _same_layout(derived, shape, info):
        what = derived.kind if isinstance(derived, ImageShape) else "no image"
        raise _changed(handle, info, f"the dataset now reads as {what}, not {shape.kind}")
    if len(request.index) != len(info.shape or ()):
        raise SelectionError(
            f"'{info.path}' has {len(info.shape or ())} dimensions; the image gives an index of "
            f"{len(request.index)}"
        )
    column = _column(described)
    axis = axis_for(column, request.part)
    rows, cols, channels = _extents(info, shape)
    token.check()
    tiles = _plane_tiles(ctx, handle, info, shape, request.index)
    decode = isc.decode_estimate(tiles, info, 0, rows, 0, cols, image=shape)
    square = max(rows, cols) <= SQUARE_MAX_ASPECT * min(rows, cols)
    factors = overview_factors(rows, cols, request.overview_max_pixels, square=square)
    warnings = _warnings(info)
    overview: NDArray[Any] | None = None
    offset: int | float = 0
    stats: st.ColumnStats | None = None
    flow: ImageFlow
    if tiles is not None and tiles.constant():
        flow = "constant"
        overview, offset, stats = _constant(
            tiles, column, request.part, extents=(rows, cols, channels), factors=factors
        )
    else:
        token.check()
        slicer.plan(
            handle,
            ReadRequest(
                info.path,
                _one_pixel(shape, request.index, len(info.shape or ())),
                use_cache=False,
                target_block_bytes=max(
                    tiles.chunk_bytes if tiles is not None else 0, isc.IMAGE_STEP_BYTES
                ),
                allow_temporary_budget=request.allow_temporary_budget,
            ),
        )
        flow = "io_build" if decode <= io_build_max_bytes else "worker_build"
    nbytes = measure_graph_bytes((info, shape, column, axis, tiles, stats, warnings))
    return ImageOpened(
        view=request.view,
        gen=request.gen,
        file_id=request.file_id,
        path=info.path,
        info=info,
        shape=shape,
        index=request.index,
        part=request.part,
        column=column,
        axis=axis,
        rows=rows,
        cols=cols,
        channels=channels,
        factors=factors,
        square=square,
        flow=flow,
        decode_bytes=decode,
        tiles=tiles,
        overview=overview,
        offset=offset,
        stats=stats,
        warnings=warnings,
        nbytes=nbytes,
    )


# ------------------------------------------------------------------------------ overview
def job_image_overview(
    ctx: IoContext,
    token: CancelToken,
    *,
    spec: OverviewSpec,
    file_id: int,
    state: isc.OverviewState | None = None,
) -> object:
    """Flow ``"io_build"`` (3.3): ``image_scan``'s build on this thread, ``Continue`` with an
    ``OverviewPart`` (or ``None`` when nothing is new) after the step that ends each
    :data:`IMAGE_SLICE_MS` slice, :class:`OverviewDone` at the end. While several runs of
    finished rows wait, each continuation first hands out the next one. ``file_id`` names the
    file (``OverviewSpec`` carries the dataset only)."""
    handle = ctx.handle(file_id)
    slicer = ctx.slicer
    if state is None:
        token.check()
        info = slicer.info(handle, spec.path)
        column = _column(_described(ctx, handle, spec.path, token))
        token.check()
        tiles = _plane_tiles(ctx, handle, info, spec.shape, spec.index)
        state = isc.plan_overview(slicer, handle, spec, column=column, tiles=tiles)
    follow = functools.partial(job_image_overview, spec=spec, file_id=file_id, state=state)
    try:
        if state.draining:
            token.check()
            waiting = isc.overview_part(state, now=time.monotonic(), force=True)
            if waiting is not None:
                return Continue(waiting, follow)
        deadline = time.monotonic() + IMAGE_SLICE_MS / 1e3
        while True:
            token.check()
            if not isc.overview_step(state, slicer, handle, check=token.check):
                done: OverviewDone = isc.overview_done(state)
                isc.close_overview(state)
                return done
            if time.monotonic() >= deadline:
                part = isc.overview_part(state, now=time.monotonic(), force=True)
                return Continue(part, follow)
    except BaseException:
        isc.close_overview(state)
        raise


# ------------------------------------------------------------------------------ region
def job_image_region(
    ctx: IoContext,
    token: CancelToken,
    *,
    request: RegionRequest,
    state: isc.RegionState | None = None,
    io_max_bytes: int = IMAGE_IO_REGION_MAX_BYTES,
    worker_max_bytes: int = IMAGE_WORKER_REGION_MAX_BYTES,
) -> object:
    """A detail region (3.4 #4): ``Continue(None, next)`` per step and
    ``RegionResult(route="io")`` when its decode estimate (written tiles only) is at most
    ``io_max_bytes``; else at once ``RegionResult(values=None, route="worker")`` up to
    ``worker_max_bytes`` and ``route="overview"`` above (the box clipped to the plane, the
    request's offset or 0)."""
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    if state is None:
        token.check()
        info = slicer.info(handle, request.path)
        shape = request.shape
        rows, cols, _ = _extents(info, shape)
        token.check()
        tiles = _plane_tiles(ctx, handle, info, shape, request.index)
        r1, c1 = min(request.r1, rows), min(request.c1, cols)
        r0, c0 = min(request.r0, r1), min(request.c0, c1)
        decode = isc.decode_estimate(tiles, info, r0, r1, c0, c1, image=shape)
        if decode > io_max_bytes:
            return RegionResult(
                view=request.view,
                gen=request.gen,
                seq=request.seq,
                r0=r0,
                r1=r1,
                c0=c0,
                c1=c1,
                kr=request.kr,
                kc=request.kc,
                values=None,
                offset=request.offset if request.offset is not None else 0,
                route="worker" if decode <= worker_max_bytes else "overview",
                decode_bytes=decode,
            )
        column = _column(_described(ctx, handle, request.path, token))
        state = isc.plan_region(slicer, handle, request, column=column, tiles=tiles, keep_rows=True)
    try:
        token.check()
        if not isc.region_step(state, slicer, handle, check=token.check):
            result = isc.region_result(state, route="io")
            isc.close_region(state)
            return result
    except BaseException:
        isc.close_region(state)
        raise
    follow = functools.partial(
        job_image_region,
        request=request,
        state=state,
        io_max_bytes=io_max_bytes,
        worker_max_bytes=worker_max_bytes,
    )
    return Continue(None, follow)


# ------------------------------------------------------------------------------ pixel
def job_image_pixel(ctx: IoContext, token: CancelToken, *, request: PixelRequest) -> PixelValue:
    """The stored value of one pixel (3.4 #6): a NumPy scalar of the read dtype (``value_text``
    formats it as the grid does: int64 and uint64 exact, enum labels, complex values with
    their part), or for RGB/RGBA (``request.channels`` > 0, the colour dimension last) a tuple
    of Python ints. One read through the BlockCache."""
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    token.check()
    info = slicer.info(handle, request.path)
    dims = info.shape
    if dims is None or len(dims) != len(request.index):
        raise SelectionError(
            f"'{info.path}' has {len(dims or ())} dimensions; the pixel gives {len(request.index)}"
        )
    selection: list[int | slice] = list(request.index)
    if request.channels:
        selection[-1] = slice(None)
    with slicer.read(handle, ReadRequest(info.path, tuple(selection), use_cache=True)) as result:
        values = result.array
        value: object
        if request.channels:
            value = tuple(int(v) for v in np.asarray(values).reshape(-1).tolist())
        else:
            value = np.asarray(values).reshape(-1)[0]
    return PixelValue(request.view, request.gen, request.index, value)

"""Step handlers on ``plot_scan`` for ``FakeWorker`` (Milestone 4 contract 4.2.6, 8.1.2).

``FakeWorker(step_jobs=plot_steps.handlers())`` runs ``WOp.SCAN`` and ``WOp.M4_RANGE`` as the
child's ``worker_main`` does (contract 4.2.6, the reference shape of M4_WAVE_2-0 section 3):

* :func:`scan_handler`: the column specs of the scanned dataset (its convention attributes
  read in full, as the child may), ``plot_scan.plan_scan`` on the fake process's Slicer and
  file handle, one ``scan_step`` per step with ``check()`` before every read, a ``ScanPartial``
  yielded when its cadence is due. With ``file_levels``, a ``cache_dir`` and a ``cache_key``
  a ``PyramidWriter`` at ``PlotCache.temp_path(key, pid)`` is the scan's ``LevelSink``; a sink
  ``OSError`` aborts the writer only (WARNING) and the scan goes on; at the end, when the scan
  ran at least ``min_cache_s`` and ``can_store`` still holds, ``finish`` + ``commit`` and the
  reply's ``cache_path``. The generator's ``finally`` closes the scan and aborts an uncommitted
  writer.
* :func:`range_handler`: ``plot_scan.plan_range`` / ``range_step`` / ``range_points`` with each
  ref's own spec and axis (a time series' origin read as ``plot_jobs`` reads it, so worker and
  I/O-thread views agree); the reply is a ``ViewResult`` (served, exact, level 0).

The writers each SCAN created are kept in :data:`WRITERS` (tests check that their temporaries
are gone). Thread: UI (the fake runs its jobs there).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from tests.fakes.worker import StepHandler, StepJob
from tinyh5.core import decimate as dm
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.pyramidfile import PyramidWriter
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import CONVENTION_NAMES, ColumnSpec, column_specs, convention_names
from tinyh5.services.plot_axes import AxisSpec, axis_for, numeric_block
from tinyh5.services.plot_cache import CacheKey, PlotCache
from tinyh5.services.plot_jobs import ORIGIN_ROWS
from tinyh5.services.plot_types import ColumnRef, RangeSpec, ScanSpec, ViewResult
from tinyh5.services.worker_protocol import WOp, WRequest

__all__ = ["WRITERS", "column_specs_of", "handlers", "range_handler", "scan_handler"]

log = logging.getLogger("tinyh5.fakes.plot_steps")

#: The writer each SCAN request made, by rid (``None``: no cache file).
WRITERS: dict[int, PyramidWriter | None] = {}


def column_specs_of(handle: FileHandle, slicer: Slicer, path: str) -> tuple[ColumnSpec, ...]:
    """The column specs of a dataset with every convention attribute read (the child reads
    variable-length ones too), and the root's convention attributes."""
    info = slicer.info(handle, path)
    values = _conventions(handle, slicer, path)
    root = {
        a.name: a.value
        for a in list_attrs(handle, "/", value_limit=4_096, read_vlen=False)
        if a.name in CONVENTION_NAMES and a.error is None and not a.truncated
    }
    return column_specs(info, values, root)


def _conventions(handle: FileHandle, slicer: Slicer, path: str) -> dict[str, object]:
    """The dataset's convention attributes, every one read (the child may)."""
    info = slicer.info(handle, path)
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    return {
        a.name: a.value for a in attrs if a.name in wanted and not a.truncated and a.error is None
    }


def _spec(
    specs: Sequence[ColumnSpec], ref: ColumnRef, attrs: Mapping[str, object] | None = None
) -> ColumnSpec:
    for spec in specs:
        if spec.member_path == ref.member:
            # an element of an array member (Milestone 5b): its own spec, as the child's
            return ps.column_of_ref(ref, (spec,), attrs) if ref.element is not None else spec
    return specs[0]


def _specs_for(handle: FileHandle, slicer: Slicer, refs: Sequence[ColumnRef]) -> list[ColumnSpec]:
    cache: dict[str, tuple[ColumnSpec, ...]] = {}
    out: list[ColumnSpec] = []
    for ref in refs:
        if ref.path not in cache:
            cache[ref.path] = column_specs_of(handle, slicer, ref.path)
        attrs = _conventions(handle, slicer, ref.path) if ref.element is not None else None
        out.append(_spec(cache[ref.path], ref, attrs))
    return out


def _origin(
    slicer: Slicer, handle: FileHandle, ref: ColumnRef, spec: ColumnSpec
) -> int | float | None:
    """A time series' first finite aggregation value among its first ``ORIGIN_ROWS`` written
    rows (``plot_jobs``' rule), else its fill value."""
    info = slicer.info(handle, ref.path)
    shape = info.shape or ()
    n = int(shape[ref.axis]) if shape else 0
    fill = slicer.fill_runs(handle, ref.path, axis=ref.axis, index=ref.index)
    runs = [(0, n)] if fill is None or fill.fill is None else fill.written.tolist()
    left = ORIGIN_ROWS
    for a, b in runs:
        stop = min(int(b), int(a) + left)
        sel = tuple(
            slice(int(a), stop) if d == ref.axis else int(i) for d, i in enumerate(ref.index)
        )
        request = ReadRequest(
            info.path,
            selection=sel,
            fields=(ref.member[0],) if ref.member else None,
            use_cache=False,
            block_axis=ref.axis,
        )
        with slicer.read(handle, request) as result:
            data: Any = ps.ref_values(result.array, ref)
            agg = numeric_block(np.array(data).reshape(-1), spec, ref.part)
        good = np.isfinite(agg) if agg.dtype.kind == "f" else agg != dm.NAT
        idx = np.flatnonzero(good)
        if idx.shape[0]:
            first: int | float = agg[int(idx[0])].item()
            return first
        left -= stop - int(a)
        if left <= 0:
            break
    if fill is not None and fill.fill is not None:
        leaf: Any = ps.ref_values(fill.fill, ref)
        value = numeric_block(np.asarray(leaf).reshape(1), spec, ref.part)
        ok = np.isfinite(value) if value.dtype.kind == "f" else value != dm.NAT
        if bool(ok[0]):
            item: int | float = value[0].item()
            return item
    return None


def _axis(slicer: Slicer, handle: FileHandle, ref: ColumnRef, spec: ColumnSpec) -> AxisSpec:
    specs = column_specs_of(handle, slicer, ref.path)
    label = ref.label(specs)
    axis = axis_for(spec, ref.part, name=label)
    if axis.kind in ("time", "duration"):
        origin = _origin(slicer, handle, ref, spec)
        if origin is not None:
            axis = axis_for(spec, ref.part, origin=origin, name=label)
    return axis


def scan_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.SCAN`` as ``worker_main`` runs it (module docstring)."""
    spec = request.spec
    if not isinstance(spec, ScanSpec):
        raise TypeError(f"a SCAN carries a ScanSpec, not {type(spec).__name__}")
    slicer = job.slicer
    handle = job.handle()
    columns = _specs_for(handle, slicer, spec.refs)
    cache: PlotCache | None = None
    key: CacheKey | None = None
    writer: PyramidWriter | None = None
    if spec.file_levels and spec.cache_dir is not None and spec.cache_key is not None:
        try:
            cache = PlotCache(Path(spec.cache_dir), spec.cache_cap, min_free=spec.cache_min_free)
            key = CacheKey.from_json(spec.cache_key)
            writer = PyramidWriter(
                str(cache.temp_path(key, job.pid)),
                spec.n,
                np.dtype(key.dtype),
                spec.file_levels,
                key.as_json(),
            )
        except OSError:
            log.warning("plot cache: the scan of %s writes no cache file", spec.path)
            writer = None
    WRITERS[request.rid] = writer
    committed: Path | None = None
    state = ps.plan_scan(slicer, handle, spec, columns=columns, sink=writer)
    started = time.monotonic()
    try:
        while True:
            try:
                more = ps.scan_step(state, slicer, job.handle(), check=job.check)
                partial = ps.scan_partial(state, now=time.monotonic())
            except OSError:
                if writer is None:
                    raise
                log.warning("plot cache: writing %s failed; the scan goes on", writer.path)
                writer.abort()
                writer = None
                ps.detach_sink(state)
                continue
            yield partial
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
            try:
                writer.finish(*ps.sink_header(state))
                committed = cache.commit(Path(writer.path), key)
            except (OSError, ValueError):
                log.warning("plot cache: committing %s failed", writer.path)
                committed = None
        return replace(result, cache_path=None if committed is None else str(committed))
    finally:
        ps.close_scan(state)
        if writer is not None and committed is None:
            writer.abort()


def range_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.M4_RANGE`` as ``worker_main`` runs it: the exact M4 of a view (module
    docstring)."""
    spec = request.spec
    if not isinstance(spec, RangeSpec):
        raise TypeError(f"an M4_RANGE carries a RangeSpec, not {type(spec).__name__}")
    slicer = job.slicer
    handle = job.handle()
    refs = [*spec.refs, *([spec.x] if spec.x is not None else [])]
    columns = _specs_for(handle, slicer, refs)
    axes = [_axis(slicer, handle, ref, col) for ref, col in zip(refs, columns, strict=True)]
    state = ps.plan_range(slicer, handle, spec, columns=columns, axes=axes)
    try:
        while ps.range_step(state, slicer, job.handle(), check=job.check):
            yield None
        points = ps.range_points(state)
        decode = 0
        for ref in refs:
            info = slicer.info(handle, ref.path)
            fill = slicer.fill_runs(handle, ref.path, axis=ref.axis, index=ref.index)
            decode += ps.decode_estimate(info, fill, spec.i0, spec.i1)
        return ViewResult(
            spec.view, spec.gen, spec.seq, spec.x0, spec.x1, spec.i0, spec.i1, spec.grid,
            True, True, 0, points, decode,
        )  # fmt: skip
    finally:
        ps.close_range(state)


def handlers() -> Mapping[WOp, StepHandler]:
    """``FakeWorker(step_jobs=handlers())``."""
    return {WOp.SCAN: scan_handler, WOp.M4_RANGE: range_handler}

"""``services.image_scan`` (Milestone 5a contract 4.2.2, 3.3, 3.4, 8.1.2 "test_image_scan.py").

Overviews and regions are built through a real ``Slicer`` on the ci fixtures and ``tmp_path``
images and compared with brute force: ``core.imaging.BlockAccumulator`` (or
``rgb_block_means``) over the plane read directly with h5py, and closed forms for the huge
``/sparse`` and ``/grid_1e10x1e6`` planes, whose formulas the fixture manifest records. A spy on
``Slicer.read`` shows which tiles a build decodes, in which order, and that ``check()`` runs
before every read.
"""

from __future__ import annotations

import gc
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore, property_trials
from tests.services.plain import assert_plain
from tinyh5.core import stats as st
from tinyh5.core.budget import PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector, to_real
from tinyh5.core.errors import BudgetExceededError, ChunkTooLargeError
from tinyh5.core.filehandle import FileHandle, open_file
from tinyh5.core.imaging import (
    FLOAT32_MAX,
    BlockAccumulator,
    overview_factors,
    reduced_shape,
    rgb_block_means,
)
from tinyh5.core.slicer import PlaneTiles, ReadRequest, Slicer
from tinyh5.core.util import MiB, ceil_div
from tinyh5.services import image_scan as isc
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.image_types import (
    ImageShape,
    OverviewPart,
    OverviewSpec,
    RegionPart,
    RegionRequest,
    image_shape,
)
from tinyh5.services.plot_scan import spread_order

type Array = NDArray[Any]

VIEW: Final = ("image", 0)
REGION_VIEW: Final = ("image-region", 0)
SPARSE_SHAPE: Final = (1_049_076, 131_372)
GRID_SHAPE: Final = (10**10, 10**6)


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def huge_contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


@pytest.fixture
def pandas_store(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


@pytest.fixture
def handles(budget: MemoryBudget) -> Iterator[Callable[[Path], FileHandle]]:
    opened: list[FileHandle] = []

    def get(path: Path) -> FileHandle:
        handle = open_file(str(path), budget)
        opened.append(handle)
        return handle

    yield get
    for handle in opened:
        handle.close()


# ------------------------------------------------------------------------------ helpers
def no_check() -> None:
    return None


def direct(path: Path | str, name: str, selection: Any = ()) -> Array:
    """Values read with h5py, past the read-path guard (references only)."""
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        out: Array = np.asarray(f[name][selection])
        return out


@dataclass
class Image:
    """One plane of a dataset, ready for ``plan_overview`` / ``plan_region``."""

    path: str
    shape: ImageShape
    index: tuple[int, ...]
    rows: int
    cols: int
    channels: int
    column: ColumnSpec
    tiles: PlaneTiles | None


def image(
    slicer: Slicer, handle: FileHandle, path: str, *, index: tuple[int, ...] | None = None
) -> Image:
    info = slicer.info(handle, path)
    shape = image_shape(info)
    assert isinstance(shape, ImageShape), shape
    dims = info.shape
    assert dims is not None
    idx = index if index is not None else tuple(0 for _ in dims)
    tiles = slicer.plane_tiles(
        handle,
        path,
        dims=(shape.row_dim, shape.col_dim),
        index=idx,
        channel_dim=shape.channel_dim,
    )
    channels = dims[shape.channel_dim] if shape.channel_dim is not None else 0
    column = column_specs(info, {}, {})[0]
    return Image(
        path, shape, idx, dims[shape.row_dim], dims[shape.col_dim], channels, column, tiles
    )


def spec_of(
    img: Image,
    factors: tuple[int, int] | None = None,
    *,
    part: Selector = Selector.ABS,
    partial_ms: float = 0.0,
    allowance: int = 0,
) -> OverviewSpec:
    if factors is None:
        square = max(img.rows, img.cols) <= 16 * min(img.rows, img.cols)
        factors = overview_factors(img.rows, img.cols, square=square)
    return OverviewSpec(
        VIEW, 1, 7, img.path, img.shape, img.index, part, img.rows, img.cols, img.channels,
        factors, partial_ms, allowance,
    )  # fmt: skip


def region_of(
    img: Image,
    box: tuple[int, int, int, int],
    k: tuple[int, int],
    *,
    offset: int | float | None = None,
    part: Selector = Selector.ABS,
    seq: int = 1,
) -> RegionRequest:
    r0, r1, c0, c1 = box
    return RegionRequest(
        REGION_VIEW, 1, seq, 1, img.path, img.shape, img.index, part, r0, r1, c0, c1, k[0], k[1],
        offset,
    )  # fmt: skip


@dataclass
class Built:
    parts: list[OverviewPart]
    done_parts: list[OverviewPart]
    stats: st.ColumnStats
    state: isc.OverviewState
    steps: int

    @property
    def every_part(self) -> list[OverviewPart]:
        return self.parts + self.done_parts


def build(
    slicer: Slicer,
    handle: FileHandle,
    img: Image,
    spec: OverviewSpec,
    *,
    check: Callable[[], None] = no_check,
    force: bool = False,
) -> Built:
    state = isc.plan_overview(slicer, handle, spec, column=img.column, tiles=img.tiles)
    parts: list[OverviewPart] = []
    steps = 0
    try:
        while True:
            more = isc.overview_step(state, slicer, handle, check=check)
            steps += 1
            part = isc.overview_part(state, now=time.monotonic(), force=force)
            if part is not None:
                parts.append(part)
            if not more:
                break
        done = isc.overview_done(state)
    finally:
        isc.close_overview(state)
    return Built(parts, list(done.parts), done.stats, state, steps)


def assemble(parts: Sequence[OverviewPart | RegionPart], shape: tuple[int, ...]) -> Array:
    """The overview (or region) the parts make; every output row must come exactly once and
    every part must carry the same offset."""
    rgb = len(shape) == 3
    out = np.zeros(shape, dtype=np.uint8) if rgb else np.full(shape, np.nan, dtype=np.float32)
    seen = np.zeros(shape[0], dtype=np.int64)
    offsets = {p.offset for p in parts}
    assert len(offsets) <= 1, offsets
    for p in parts:
        n = p.values.shape[0]
        assert p.values.shape[1:] == shape[1:]
        seen[p.row0 : p.row0 + n] += 1
        out[p.row0 : p.row0 + n] = p.values
        assert_plain(p, max_items=None)
    assert bool(np.all(seen == 1)), np.flatnonzero(seen != 1)[:10]
    return out


def oracle(values: Array, kr: int, kc: int, offset: int | float, *, channels: int = 0) -> Array:
    """Brute force: one ``BlockAccumulator`` over the whole plane in one window."""
    rows, cols = int(values.shape[0]), int(values.shape[1])
    acc = BlockAccumulator(0, rows, cols, kr, kc, fill=None, offset=offset, channels=channels)
    acc.add(values, 0, 0)
    return acc.finish()


def assert_stats(got: st.ColumnStats, want: st.ColumnStats) -> None:
    """Equal counts and extremes; mean and std to rounding (the build sums in its own order)."""
    assert (got.rows, got.scanned_rows, got.n_finite, got.n_nan, got.n_posinf, got.n_neginf) == (
        want.rows, want.scanned_rows, want.n_finite, want.n_nan, want.n_posinf, want.n_neginf,
    )  # fmt: skip
    assert (got.min, got.max, got.exact) == (want.min, want.max, want.exact)
    scale = max((abs(float(v)) for v in (want.min, want.max) if v is not None), default=1.0)
    for a, b in ((got.mean, want.mean), (got.std, want.std)):
        if b is None:
            assert a is None
        else:
            assert a == pytest.approx(b, rel=1e-12, abs=1e-12 * (1.0 + scale))


def assert_same(got: Array, want: Array) -> None:
    """Equal NaN positions and values within one float32 ulp (exact for uint8 colours)."""
    assert got.shape == want.shape, (got.shape, want.shape)
    if got.dtype == np.uint8:
        np.testing.assert_array_equal(got, want)
        return
    nan_got, nan_want = np.isnan(got), np.isnan(want)
    np.testing.assert_array_equal(nan_got, nan_want)
    np.testing.assert_array_max_ulp(got[~nan_got], want[~nan_want].astype(np.float32), maxulp=1)


@dataclass
class ReadSpy:
    """``Slicer.read`` and ``check()`` calls in order, with the boxes read."""

    events: list[str] = field(default_factory=list)
    boxes: list[tuple[str, tuple[Any, ...]]] = field(default_factory=list)
    plan_peaks: list[int] = field(default_factory=list)
    slicer: Slicer | None = None

    def check(self) -> None:
        self.events.append("check")

    @property
    def reads(self) -> int:
        return len(self.boxes)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> ReadSpy:
    record = ReadSpy()
    real = Slicer.read

    def read(self: Slicer, handle: FileHandle, request: ReadRequest) -> Any:
        record.events.append("read")
        assert isinstance(request.selection, tuple)
        record.boxes.append((request.path, request.selection))
        record.plan_peaks.append(self.plan(handle, request).cost.peak)
        return real(self, handle, request)

    monkeypatch.setattr(Slicer, "read", read)
    return record


def tiles_read(
    boxes: Sequence[tuple[str, tuple[Any, ...]]], tile: tuple[int, int], dims: tuple[int, int]
) -> list[tuple[int, int]]:
    """The tiles each read box touches (with repeats), in read order."""
    out: list[tuple[int, int]] = []
    for _, sel in boxes:
        rs, cs = sel[dims[0]], sel[dims[1]]
        out.extend(
            (tr, tc)
            for tr in range(rs.start // tile[0], ceil_div(rs.stop, tile[0]))
            for tc in range(cs.start // tile[1], ceil_div(cs.stop, tile[1]))
        )
    return out


def manifest_chunks(fixtures: FixtureStore, name: str) -> list[tuple[int, int]]:
    info = fixtures.manifest()["fixtures"]["huge_sparse"]["info"][name]
    return sorted((int(a), int(b)) for a, b in info["written_chunks"])


def write(path: Path, name: str, data: Array, **kw: Any) -> None:
    with h5py.File(path, "a") as f:
        f.create_dataset(name, data=data, **kw)


# ------------------------------------------------------------------------------ constants
def test_constants_follow_the_contract() -> None:
    assert 8 * MiB == isc.IMAGE_STEP_BYTES
    assert 1 * MiB == isc.IMAGE_SMALL_TILE
    assert isc.IMAGE_COMPUTE_SLICE == 1 << 20
    assert isc.IMAGE_ACC_MAX_PIXELS == 1 << 19
    assert set(isc.__all__) >= {
        "OverviewState", "RegionState", "decode_estimate", "plan_overview", "overview_step",
        "overview_part", "overview_done", "close_overview", "plan_region", "region_step",
        "region_part", "region_result", "close_region",
    }  # fmt: skip


# ------------------------------------------------------------------------------ overviews
@pytest.mark.parametrize(
    ("name", "factors", "plane"),
    [
        ("/images/large", (2, 2), None),
        ("/images/large", (3, 7), None),
        ("/images/gray", (1, 1), None),
        ("/images/gray", (4, 8), None),
        ("/images/stack", (1, 1), 5),
        ("/images/stack", (2, 3), 11),
        ("/filters/zstd", (1, 1), None),
        ("/filters/zstd", (4, 4), None),
        ("/layouts/chunked_all_builtin", (2, 2), None),
        ("/layouts/chunked_nbit", (3, 3), None),
        ("/layouts/contiguous", (7, 1), None),
    ],
)
def test_gray_overviews_equal_brute_force(  # noqa: PLR0917  (pytest fixtures)
    zoo: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    budget: MemoryBudget,
    name: str,
    factors: tuple[int, int],
    plane: int | None,
) -> None:
    handle = handles(zoo)
    index = (plane, 0, 0) if plane is not None else None
    img = image(slicer, handle, name, index=index)
    start = budget.used()
    got = build(slicer, handle, img, spec_of(img, factors))
    assert budget.used() == start
    shape = reduced_shape(img.rows, img.cols, *factors)
    overview = assemble(got.every_part, shape)
    values = direct(zoo, name, plane if plane is not None else ())
    offset = got.every_part[0].offset
    assert_same(overview, oracle(values, *factors, offset))
    # exact statistics over every stored pixel (core.stats)
    moments = st.Moments()
    moments.update(values)
    assert_stats(got.stats, moments.result(rows=img.rows * img.cols, exact=True))


def test_overview_of_an_offset_dtype_holds_residuals(
    zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """int32 is not exact in float32: the build fixes its offset at the first stored value (no
    fill pixel) and every part carries it; ``offset + residual`` is the block mean."""
    handle = handles(zoo)
    img = image(slicer, handle, "/layouts/chunked_all_builtin")
    got = build(slicer, handle, img, spec_of(img, (1, 1)))
    values = direct(zoo, img.path)
    offset = got.every_part[0].offset
    assert offset == int(values[0, 0])
    overview = assemble(got.every_part, (img.rows, img.cols))
    np.testing.assert_array_equal(overview.astype(np.float64) + offset, values.astype(np.float64))


@pytest.mark.parametrize("factors", [(1, 1), (3, 5), (2, 2)])
def test_rgb_overview_rounds_channel_means(
    zoo: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    factors: tuple[int, int],
) -> None:
    handle = handles(zoo)
    img = image(slicer, handle, "/images/rgb")
    assert img.channels == 3
    got = build(slicer, handle, img, spec_of(img, factors))
    shape = (*reduced_shape(img.rows, img.cols, *factors), 3)
    overview = assemble(got.every_part, shape)
    values = direct(zoo, img.path)
    np.testing.assert_array_equal(overview, rgb_block_means(values, *factors))
    assert {p.offset for p in got.every_part} == {0}
    # colour images get pixel counts only
    pixels = img.rows * img.cols
    assert (got.stats.n_finite, got.stats.rows, got.stats.min, got.stats.std) == (
        pixels,
        pixels,
        None,
        None,
    )


def test_native_carray_and_stack_planes(
    pandas_store: Path, zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    handle = handles(pandas_store)
    img = image(slicer, handle, "/native/carray")
    got = build(slicer, handle, img, spec_of(img))
    overview = assemble(got.every_part, (img.rows, img.cols))
    assert_same(overview, oracle(direct(pandas_store, img.path), 1, 1, 0))
    # every plane of /images/stack (16 x 256 x 256 int16, contiguous) as its own overview
    handle = handles(zoo)
    full = direct(zoo, "/images/stack")
    for k in (0, 7, 15):
        img = image(slicer, handle, "/images/stack", index=(k, 0, 0))
        got = build(slicer, handle, img, spec_of(img, (2, 2)))
        assert_same(assemble(got.every_part, (128, 128)), oracle(full[k], 2, 2, 0))


def sparse_oracle(fr: int, fc: int, written: set[tuple[int, int]]) -> Array:
    """``/sparse`` (fill -1.0, written chunks hold ``row + col * 2**-20``): residuals of offset
    -1.0 at factors that divide the 1024 x 1024 chunks."""
    rows, cols = SPARSE_SHAPE
    out_r, out_c = reduced_shape(rows, cols, fr, fc)
    r_lo = np.arange(out_r, dtype=np.float64) * fr
    r_hi = np.minimum(r_lo + fr, rows)
    c_lo = np.arange(out_c, dtype=np.float64) * fc
    c_hi = np.minimum(c_lo + fc, cols)
    r_mean = (r_lo + r_hi - 1) / 2
    c_mean = (c_lo + c_hi - 1) / 2
    means = r_mean[:, None] + c_mean[None, :] * 2.0**-20
    mask = np.zeros((out_r, out_c), dtype=bool)
    for tr, tc in written:
        mask[tr * 1024 // fr : ceil_div((tr + 1) * 1024, fr), tc * 1024 // fc : ceil_div(
            (tc + 1) * 1024, fc
        )] = True  # fmt: skip
    return np.where(mask, means + 1.0, 0.0)


def test_sparse_overview_reads_only_the_written_chunks(
    huge_sparse: Path,
    fixtures: FixtureStore,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    spy: ReadSpy,
) -> None:
    """``/sparse`` (12 written 8 MiB gzip chunks of 1,025 x 129): its 2,049 x 257 overview
    reads exactly those chunks, once each, in the spread order of the bands holding them; the
    other 1,015 bands are finished in the plan. The statistics count the 1.38 x 10^11 fill
    pixels by ``update_constant``."""
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/sparse")
    spec = spec_of(img)
    assert spec.factors == (512, 512)
    written = manifest_chunks(fixtures, "sparse")
    got = build(slicer, handle, img, spec, check=spy.check)
    assert sorted(tiles_read(spy.boxes, (1024, 1024), (0, 1))) == written
    assert spy.reads == 12
    # bands: one per chunk row; only those holding a written chunk are stepped, in spread order
    work = sorted({tr for tr, _ in written})
    assert list(got.state.bands) == [work[i] for i in spread_order(len(work))]
    read_rows = [sel[0].start // 1024 for _, sel in spy.boxes]
    assert list(dict.fromkeys(read_rows)) == list(got.state.bands)
    assert got.state.decode_bytes == 12 * 8 * MiB
    overview = assemble(got.every_part, (2049, 257))
    assert {p.offset for p in got.every_part} == {-1.0}
    assert_same(overview, sparse_oracle(512, 512, set(written)))
    # exact statistics: the written chunks read with h5py, the fill by update_constant
    moments = st.Moments()
    for tr, tc in written:
        chunk = np.s_[tr * 1024 : (tr + 1) * 1024, tc * 1024 : (tc + 1) * 1024]
        moments.update(direct(huge_sparse, "/sparse", chunk))
    total = SPARSE_SHAPE[0] * SPARSE_SHAPE[1]
    written_px = moments.n
    moments.update_constant(total - written_px, np.float64(-1.0))
    assert total - written_px == 137_808_805_888  # about 1.38 x 10^11 fill pixels
    want = moments.result(rows=total, exact=True)
    assert (got.stats.n_finite, got.stats.min, got.stats.max) == (total, -1.0, want.max)
    assert got.stats.exact
    assert got.stats.mean == pytest.approx(want.mean, rel=1e-12)
    assert got.stats.std == pytest.approx(want.std, rel=1e-9)


def grid_oracle(fr: int, fc: int, written: Sequence[tuple[int, int]]) -> NDArray[np.float64]:
    """``/grid_1e10x1e6`` (fill -1, written chunks hold ``row * 10**6 + col``): residuals of
    offset -1 at ``fc`` = 1024 (one chunk column per block), exact through Fractions."""
    rows, cols = GRID_SHAPE
    out_r, out_c = reduced_shape(rows, cols, fr, fc)
    out = np.zeros((out_r, out_c), dtype=np.float64)
    sums: dict[tuple[int, int], tuple[int, int]] = {}
    for tr, tc in written:
        a, b = tr * 1024, min((tr + 1) * 1024, rows)
        c, d = tc * 1024, min((tc + 1) * 1024, cols)
        total = 10**6 * (b * (b - 1) // 2 - a * (a - 1) // 2) * (d - c) + (
            d * (d - 1) // 2 - c * (c - 1) // 2
        ) * (b - a)
        key = (a // fr, c // fc)
        s, n = sums.get(key, (0, 0))
        sums[key] = (s + total, n + (b - a) * (d - c))
    for (i, j), (s, n) in sums.items():
        h = min((i + 1) * fr, rows) - i * fr
        w = min((j + 1) * fc, cols) - j * fc
        mean = Fraction(s + (-1) * (h * w - n), h * w)
        out[i, j] = float(mean + 1)
    return out


def test_grid_overview_is_stretched_and_steps_only_its_written_bands(
    huge_sparse: Path,
    fixtures: FixtureStore,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    spy: ReadSpy,
) -> None:
    """``/grid_1e10x1e6``: 1,193 x 977 stretched overview pixels (factors 2^23 x 2^10); the
    1,193 bands of 8,192 chunk rows hold its 12 written chunks in 5 bands: those 5 are stepped
    (12 reads, one per chunk), every other band is finished in the plan."""
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/grid_1e10x1e6")
    spec = spec_of(img)
    assert spec.factors == (1 << 23, 1 << 10)
    assert reduced_shape(*GRID_SHAPE, *spec.factors) == (1193, 977)
    written = manifest_chunks(fixtures, "grid_1e10x1e6")
    got = build(slicer, handle, img, spec, check=spy.check)
    assert sorted(tiles_read(spy.boxes, (1024, 1024), (0, 1))) == written
    assert spy.reads == 12
    bands = sorted({tr * 1024 // (1 << 23) for tr, _ in written})
    assert len(bands) == 5
    assert sorted(got.state.bands) == bands
    assert list(got.state.bands) == [bands[i] for i in spread_order(len(bands))]
    overview = assemble(got.every_part, (1193, 977))
    assert {p.offset for p in got.every_part} == {-1}
    assert_same(overview, grid_oracle(*spec.factors, written))
    stats = got.stats
    assert stats.exact
    assert (stats.n_finite, stats.min, stats.max) == (10**16, -1, 9_999_999_999_999_999)
    assert isinstance(stats.max, int)


def test_contiguous_unallocated_plane_is_arithmetic(
    huge_contig: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], spy: ReadSpy
) -> None:
    """``/contig_2d_400g`` (never allocated, fill -2.0): every band is fill, nothing is read,
    the offset is the fill and every residual 0."""
    handle = handles(huge_contig)
    img = image(slicer, handle, "/contig_2d_400g")
    assert img.tiles is not None
    assert img.tiles.constant()
    spec = spec_of(img)
    got = build(slicer, handle, img, spec)
    assert spy.reads == 0
    shape = reduced_shape(img.rows, img.cols, *spec.factors)
    overview = assemble(got.every_part, shape)
    assert {p.offset for p in got.every_part} == {-2.0}
    assert bool(np.all(overview == 0.0))
    assert got.stats.n_finite == img.rows * img.cols
    assert (got.stats.min, got.stats.max, got.stats.std) == (-2.0, -2.0, 0.0)


def test_bands_of_a_chunked_image_follow_the_spread_order(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], spy: ReadSpy
) -> None:
    """64 bands of one chunk row each (every chunk written, so not listed): built in
    ``spread_order(64)``, one read per band (its 4 small chunks batched)."""
    path = tmp_path / "bands.h5"
    data = np.arange(1024 * 256, dtype=np.float32).reshape(1024, 256)
    write(path, "img", data, chunks=(16, 64))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    got = build(slicer, handle, img, spec_of(img, (1, 1)))
    assert list(got.state.bands) == spread_order(64)
    assert [sel[0].start // 16 for _, sel in spy.boxes] == spread_order(64)
    assert_same(assemble(got.every_part, (1024, 256)), data)


def test_odd_chunks_take_the_straddling_group_fallback(
    tmp_path: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    budget: MemoryBudget,
    spy: ReadSpy,
) -> None:
    """999 x 1001 chunks at factors (2, 2): a band of 1,998 rows is 999 output rows and the
    smallest tile-aligned group 1,001 output columns, about 2^20 pixels; groups then follow
    the factor only (1,048 columns), the accumulator stays within IMAGE_ACC_MAX_PIXELS and
    every tile crossing a group bound is decoded once per group, as the estimate counts."""
    path = tmp_path / "odd.h5"
    rng = np.random.default_rng(5)
    data = rng.standard_normal((2000, 2100)).astype(np.float32)
    data[17, 40] = np.nan
    data[1500, 2050] = np.inf
    write(path, "img", data, chunks=(999, 1001))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    budget.reset_peaks()
    base = budget.used(READ_SCRATCH)
    got = build(slicer, handle, img, spec_of(img, (2, 2)))
    assert got.state.build.groups.count > 1
    assert 0 < got.state.max_acc_pixels <= isc.IMAGE_ACC_MAX_PIXELS
    touched = tiles_read(spy.boxes, (999, 1001), (0, 1))
    assert len(touched) > len(set(touched))  # straddling tiles were decoded again
    tile_bytes = 999 * 1001 * 4
    assert got.state.decode_bytes == len(touched) * tile_bytes
    assert_same(assemble(got.every_part, (1000, 1050)), oracle(data, 2, 2, 0))
    # peak: the accumulator (8 MiB), one read, and finished rows waiting for their part
    peak = budget.peak(READ_SCRATCH) - base
    assert peak <= 8 * MiB + max(spy.plan_peaks) + 1000 * 1050 * 4


def test_partials_deliver_every_row_once_at_the_cadence(
    huge_sparse: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """With ``partial_ms=0`` a part comes after every step that finished rows (or moved the
    progress); ``assemble`` checks every row comes exactly once (plan pieces included), the
    rows done grow to the total and the statistics are approximate until the end."""
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/sparse")
    got = build(slicer, handle, img, spec_of(img))
    assemble(got.every_part, (2049, 257))
    done = [p.rows_done for p in got.parts]
    assert done == sorted(done)
    assert all(not p.stats.exact for p in got.parts)
    assert all(p.rows_total == SPARSE_SHAPE[0] for p in got.every_part)
    assert got.parts[0].values.shape[0] > 0  # the fill bands of the plan go out first
    # the cadence: with 10 s only the plan's fill rows go out before the end (at once)
    slow = build(slicer, handle, img, spec_of(img, partial_ms=10_000.0))
    assert slow.parts
    assert all(bool(np.all(p.values == 0.0)) for p in slow.parts)  # fill: residual 0
    assemble(slow.every_part, (2049, 257))


def test_pending_rows_make_a_part_due(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """Rows waiting for a part make it due at PART_PENDING_BYTES whatever the cadence, so the
    worker holds about one band of them."""
    path = tmp_path / "wide.h5"
    data = np.ones((2048, 1024), dtype=np.float32)
    write(path, "img", data, chunks=(512, 1024))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    state = isc.plan_overview(
        slicer, handle, spec_of(img, (1, 1), partial_ms=60_000.0), column=img.column,
        tiles=img.tiles,
    )  # fmt: skip
    try:
        parts = []
        while isc.overview_step(state, slicer, handle, check=no_check):
            assert state.build.pending_bytes <= isc.PART_PENDING_BYTES
            part = isc.overview_part(state, now=time.monotonic())
            assert part is not None  # each band is 2 MiB of rows
            parts.append(part)
        parts.extend(isc.overview_done(state).parts)
    finally:
        isc.close_overview(state)
    assert_same(assemble(parts, (2048, 1024)), data)


def test_nan_rows_wait_for_the_offset(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """float64 needs an offset; its first bands are all NaN: their rows wait (as constants,
    no memory) until a finite value fixes the offset, so every part carries the same one."""
    path = tmp_path / "nan.h5"
    data = np.full((512, 128), np.nan)
    data[400:, :] = 1e9 + 0.5 * np.arange(112 * 128).reshape(112, 128)
    write(path, "img", data, chunks=(64, 128))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    state = isc.plan_overview(slicer, handle, spec_of(img, (1, 1)), column=img.column,
                              tiles=img.tiles)  # fmt: skip
    parts: list[OverviewPart] = []

    def known() -> bool:
        return state.offset is not None

    try:
        assert not known()
        while isc.overview_step(state, slicer, handle, check=no_check):
            part = isc.overview_part(state, now=time.monotonic(), force=True)
            if not known():
                assert part is None
                assert state.build.pending_bytes == 0
            elif part is not None:
                parts.append(part)
        parts.extend(isc.overview_done(state).parts)
    finally:
        isc.close_overview(state)
    overview = assemble(parts, (512, 128))
    offset = parts[0].offset
    assert isinstance(offset, float)
    assert offset in set(data[np.isfinite(data)].tolist())
    restored = overview.astype(np.float64) + offset
    np.testing.assert_array_equal(np.isnan(restored), np.isnan(data))
    assert len(np.unique(restored[400:])) == 112 * 128  # every 0.5 step kept


@pytest.mark.parametrize(
    ("dtype", "base", "step", "distinct"),
    [
        (np.int64, 1_700_000_000_000_000_000, 1, 10_000),  # ns times near 2023
        (np.uint64, 1 << 63, 1000, 1000),
        (np.float64, 1e9, 0.5, 1000),
    ],
)
def test_one_offset_keeps_the_variation(  # noqa: PLR0917  (pytest fixtures)
    tmp_path: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    dtype: Any,
    base: int | float,
    step: int | float,
    distinct: int,
) -> None:
    """int64 nanosecond times, uint64 near 2^63 and f8 ``1e9 + 0.5 k`` keep their variation in
    float32 residuals of one offset, in the overview and in a region (contract 4.1.1)."""
    path = tmp_path / "offset.h5"
    n = distinct
    if dtype is np.float64:
        values = np.asarray([base + step * k for k in range(n)], dtype=np.float64)
    else:
        values = np.asarray([base + step * k for k in range(n)], dtype=dtype)
    plane = np.resize(values, (max(64, ceil_div(n, 64)), 64))
    write(path, "img", plane, chunks=(32, 64))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    got = build(slicer, handle, img, spec_of(img, (1, 1)))
    overview = assemble(got.every_part, plane.shape)
    offset = got.every_part[0].offset
    assert offset == plane.reshape(-1)[0]
    assert len(np.unique(overview)) == len(np.unique(plane))
    # a region fixes its own offset when none is given, and keeps the variation too
    req = region_of(img, (0, plane.shape[0], 0, 64), (1, 1))
    state = isc.plan_region(slicer, handle, req, column=img.column, tiles=img.tiles,
                            keep_rows=True)  # fmt: skip
    try:
        while isc.region_step(state, slicer, handle, check=no_check):
            pass
        result = isc.region_result(state, route="io")
    finally:
        isc.close_region(state)
    assert result.values is not None
    assert len(np.unique(result.values)) == len(np.unique(plane))
    # exact readouts: Python arithmetic on the residual of an integer kind
    if dtype is not np.float64:
        assert offset + int(result.values[0, 1]) == int(plane[0, 1])


def test_huge_values_are_clipped_never_nan(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """f8 ``1e39`` and ``3e300`` beside small values: residuals beyond float32 clip to
    ±FLOAT32_MAX (the end colours), never NaN or Inf."""
    path = tmp_path / "huge.h5"
    data = np.zeros((128, 128))
    data[0, 0] = 1.0
    data[10:20, :] = 1e39
    data[30:40, :] = 3e300
    data[50:60, :] = -3e300
    write(path, "img", data)
    handle = handles(path)
    img = image(slicer, handle, "/img")
    for factors in ((1, 1), (4, 4)):
        got = build(slicer, handle, img, spec_of(img, factors))
        overview = assemble(got.every_part, reduced_shape(128, 128, *factors))
        assert bool(np.all(np.isfinite(overview)))
        assert float(overview.max()) == np.float32(FLOAT32_MAX)
        assert float(overview.min()) == -np.float32(FLOAT32_MAX)


def test_complex_parts(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    path = tmp_path / "complex.h5"
    rng = np.random.default_rng(11)
    data = (rng.standard_normal((96, 80)) + 1j * rng.standard_normal((96, 80))).astype(np.complex64)
    write(path, "img", data, chunks=(32, 40))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    for part in (Selector.ABS, Selector.REAL, Selector.IMAG, Selector.PHASE):
        got = build(slicer, handle, img, spec_of(img, (3, 2), part=part))
        overview = assemble(got.every_part, (32, 40))
        assert {p.offset for p in got.every_part} == {0}  # complex64 parts are float32
        assert_same(overview, oracle(to_real(data, part), 3, 2, 0))


def test_steps_decode_at_most_the_step_or_one_chunk(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], spy: ReadSpy
) -> None:
    """Small chunks are batched up to IMAGE_STEP_BYTES, unchunked data is read in windows of at
    most IMAGE_STEP_BYTES, and a chunk larger than that is one step of its own."""
    path = tmp_path / "steps.h5"
    small = np.arange(1024 * 2048, dtype=np.float32).reshape(1024, 2048)
    write(path, "small", small, chunks=(64, 64))  # 16 KiB chunks
    contiguous = np.linspace(0.0, 1.0, 1536 * 2048).reshape(1536, 2048)
    write(path, "contig", contiguous)  # 24 MiB in 8 MiB windows
    big = np.zeros((1024, 3072))
    big[:, 1536:] = 1.0
    write(path, "big", big, chunks=(1024, 1536), compression="gzip")  # 12 MiB chunks
    handle = handles(path)
    for name, chunk in (("/small", 64 * 64 * 4), ("/contig", 0), ("/big", 1024 * 1536 * 8)):
        spy.boxes.clear()
        img = image(slicer, handle, name)
        got = build(slicer, handle, img, spec_of(img, (2, 2)))
        assert got.state.build.max_read_decode <= max(isc.IMAGE_STEP_BYTES, chunk)
        for _, sel in spy.boxes:
            rows = sel[0].stop - sel[0].start
            cols = sel[1].stop - sel[1].start
            if chunk == 0:
                assert rows * cols * 8 <= isc.IMAGE_STEP_BYTES
            elif chunk > isc.IMAGE_STEP_BYTES:
                assert (rows, cols) == (1024, 1536)  # one chunk per read
            else:
                tiles = ceil_div(rows, 64) * ceil_div(cols, 64)
                assert tiles * chunk <= isc.IMAGE_STEP_BYTES
        assert spy.reads == got.state.reads
        values = direct(path, name)
        assert_same(assemble(got.every_part, reduced_shape(img.rows, img.cols, 2, 2)),
                    oracle(values, 2, 2, got.every_part[0].offset))  # fmt: skip


def test_check_runs_before_every_read(
    zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], spy: ReadSpy
) -> None:
    handle = handles(zoo)
    img = image(slicer, handle, "/images/large")
    build(slicer, handle, img, spec_of(img, (2, 2)), check=spy.check)
    assert spy.reads == 4
    for k, event in enumerate(spy.events):
        if event == "read":
            assert spy.events[k - 1] == "check"


def test_reservations_are_made_and_refused(
    zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], budget: MemoryBudget
) -> None:
    """The plan reserves its band accumulator in read_scratch; refused, it raises
    BudgetExceededError with the raise that lets it through, and holds nothing; an approved
    raise of that size lets it through."""
    handle = handles(zoo)
    img = image(slicer, handle, "/images/large")
    spec = spec_of(img, (2, 2))
    acc = 256 * 1024 * 16  # a band of 512 rows: 256 x 1024 output pixels, 16 B each
    hog = budget.reserve(PLOT_BUFFERS, budget.available() - 1 * MiB, force=True)
    try:
        start = budget.used()
        with pytest.raises(BudgetExceededError) as caught:
            isc.plan_overview(slicer, handle, spec, column=img.column, tiles=img.tiles)
        assert budget.used() == start
        need = caught.value.required_raise
        assert need is not None
        assert acc - 1 * MiB <= need <= acc
        state = isc.plan_overview(
            slicer, handle, spec_of(img, (2, 2), allowance=need), column=img.column,
            tiles=img.tiles,
        )  # fmt: skip
        assert budget.used() == start + acc
        isc.close_overview(state)
        isc.close_overview(state)  # idempotent
        assert budget.used() == start
        req = region_of(img, (0, 2048, 0, 2048), (2, 2))
        with pytest.raises(BudgetExceededError) as caught:
            isc.plan_region(slicer, handle, req, column=img.column, tiles=img.tiles,
                            keep_rows=True)  # fmt: skip
        assert caught.value.required_raise is not None
        assert budget.used() == start
    finally:
        hog.release()


def test_bigchunk_2g_is_refused(
    huge_sparse: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], budget: MemoryBudget
) -> None:
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/bigchunk_2g")
    start = budget.used()
    state = isc.plan_overview(slicer, handle, spec_of(img), column=img.column, tiles=img.tiles)
    with pytest.raises(ChunkTooLargeError):
        isc.overview_step(state, slicer, handle, check=no_check)
    isc.close_overview(state)
    assert budget.used() == start


def test_a_refused_step_can_be_repeated(
    tmp_path: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A BudgetExceededError of a read leaves the state as it was: the worker makes room and
    repeats the step, and the overview is the same as without the refusal."""
    path = tmp_path / "retry.h5"
    data = np.arange(256 * 256, dtype=np.float64).reshape(256, 256)
    write(path, "img", data, chunks=(32, 256))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    real = Slicer.read
    calls = {"n": 0}

    def flaky(self: Slicer, h: FileHandle, request: ReadRequest) -> Any:
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise BudgetExceededError(1, 0, account=READ_SCRATCH)
        return real(self, h, request)

    monkeypatch.setattr(Slicer, "read", flaky)
    state = isc.plan_overview(slicer, handle, spec_of(img, (2, 2)), column=img.column,
                              tiles=img.tiles)  # fmt: skip
    parts: list[OverviewPart] = []
    try:
        while True:
            try:
                more = isc.overview_step(state, slicer, handle, check=no_check)
            except BudgetExceededError:
                continue  # the worker's _with_room: make room, step again
            part = isc.overview_part(state, now=time.monotonic())
            if part is not None:
                parts.append(part)
            if not more:
                break
        done = isc.overview_done(state)
        parts.extend(done.parts)
    finally:
        isc.close_overview(state)
    assert calls["n"] > 8
    assert_same(assemble(parts, (128, 128)), oracle(data, 2, 2, parts[0].offset))
    moments = st.Moments()
    moments.update(data)
    assert_stats(done.stats, moments.result(rows=256 * 256, exact=True))


def test_dropped_states_return_their_budget_without_gc(
    huge_sparse: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], budget: MemoryBudget
) -> None:
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/sparse")
    start = budget.used()
    gc.disable()
    try:
        state = isc.plan_overview(slicer, handle, spec_of(img), column=img.column, tiles=img.tiles)
        isc.overview_step(state, slicer, handle, check=no_check)
        assert budget.used() > start
        del state
        assert budget.used() == start
        req = region_of(img, (0, 4096, 0, 4096), (4, 4))
        region = isc.plan_region(slicer, handle, req, column=img.column, tiles=img.tiles,
                                 keep_rows=True)  # fmt: skip
        isc.region_step(region, slicer, handle, check=no_check)
        assert budget.used() > start
        del region
        assert budget.used() == start
    finally:
        gc.enable()


def test_stack_plane_with_chunks_spanning_planes(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], spy: ReadSpy
) -> None:
    """(8, 256, 256) int16 in (4, 64, 64) chunks, a few written: plane 5 reads the written
    chunks covering planes 4-7 only, the rest is fill (7)."""
    path = tmp_path / "stack.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("s", shape=(8, 256, 256), dtype="i2", chunks=(4, 64, 64),
                             fillvalue=7)  # fmt: skip
        d[4:8, 0:64, 64:128] = 3
        d[4:8, 128:192, 192:256] = -5
        d[0:4, 0:64, 0:64] = 9
    handle = handles(path)
    img = image(slicer, handle, "/s", index=(5, 0, 0))
    assert img.shape.kind == "stack"
    got = build(slicer, handle, img, spec_of(img, (1, 1)))
    assert sorted(tiles_read(spy.boxes, (64, 64), (1, 2))) == [(0, 1), (2, 3)]
    full = direct(path, "/s", 5)
    assert_same(assemble(got.every_part, (256, 256)), full.astype(np.float32))
    assert got.stats.n_finite == 256 * 256
    assert (got.stats.min, got.stats.max) == (-5, 7)


# ------------------------------------------------------------------------------ regions
def run_region(
    slicer: Slicer,
    handle: FileHandle,
    img: Image,
    req: RegionRequest,
    *,
    keep_rows: bool,
    check: Callable[[], None] = no_check,
) -> tuple[Array, list[RegionPart], isc.RegionState, int]:
    """The region on the I/O route (values) or the worker route (parts, one call after every
    step, pending rows at most one band)."""
    state = isc.plan_region(slicer, handle, req, column=img.column, tiles=img.tiles,
                            keep_rows=keep_rows)  # fmt: skip
    parts: list[RegionPart] = []
    most_pending = 0
    try:
        while True:
            more = isc.region_step(state, slicer, handle, check=check)
            most_pending = max(most_pending, state.pending_rows)
            if not keep_rows:
                while (part := isc.region_part(state)) is not None:
                    parts.append(part)
                    assert part.view == REGION_VIEW
                    assert part.seq == req.seq
            if not more:
                break
        result = isc.region_result(state, route="io" if keep_rows else "worker")
        assert_plain(result, max_items=None)
    finally:
        isc.close_region(state)
    out_shape = reduced_shape(result.r1 - result.r0, result.c1 - result.c0, req.kr, req.kc)
    if keep_rows:
        assert result.values is not None
        assert result.route == "io"
        return result.values, parts, state, most_pending
    assert result.values is None
    shape = (*out_shape, img.channels) if img.channels else out_shape
    values = assemble(parts, shape) if parts else np.zeros((0,))
    return values, parts, state, most_pending


def test_regions_equal_stored_values_and_brute_force(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """Random boxes snapped to (kr, kc): 1:1 regions equal the stored values (offset +
    residual; NaN and ±Inf kept), others the brute-force means of the box, on both routes."""
    path = tmp_path / "region.h5"
    rng = np.random.default_rng(3)
    data = 1e6 + rng.standard_normal((300, 260)) * 1000
    data[rng.random(data.shape) < 0.01] = np.nan
    data[5, 5] = np.inf
    data[6, 9] = -np.inf
    data[40:50, 40:60] = np.nan  # an all-NaN area
    write(path, "img", data, chunks=(37, 41))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    seeded = random.Random(17)
    for trial in range(min(property_trials(), 40)):
        kr, kc = seeded.choice([(1, 1), (2, 2), (3, 7), (7, 3), (64, 2), (1, 5)])
        r0 = seeded.randrange(0, 300 // kr) * kr
        c0 = seeded.randrange(0, 260 // kc) * kc
        r1 = min(300, r0 + kr * seeded.randrange(1, 60))
        c1 = min(260, c0 + kc * seeded.randrange(1, 60))
        offset = seeded.choice([None, 1e6, 0])
        req = region_of(img, (r0, r1, c0, c1), (kr, kc), offset=offset, seq=trial)
        box = data[r0:r1, c0:c1]
        for keep_rows in (True, False):
            values, _, state, _ = run_region(slicer, handle, img, req, keep_rows=keep_rows)
            got_offset = state.offset
            assert got_offset is not None
            if offset is not None:
                assert got_offset == offset
            if kr == kc == 1:
                restored = values.astype(np.float64) + got_offset
                np.testing.assert_array_equal(np.isnan(restored), np.isnan(box))
                finite = np.isfinite(box)
                np.testing.assert_array_equal(restored[~finite & ~np.isnan(box)],
                                              box[~finite & ~np.isnan(box)])  # fmt: skip
                np.testing.assert_allclose(restored[finite], box[finite], rtol=0, atol=0.07)
            else:
                assert_same(values, oracle(box, kr, kc, got_offset))


def test_region_routes_hold_bounded_memory(
    tmp_path: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    budget: MemoryBudget,
    spy: ReadSpy,
) -> None:
    """A 2^22-pixel region at kr = kc = 2: the accumulator stays within IMAGE_ACC_MAX_PIXELS;
    peak read_scratch at most 8 MiB + one read + the 16 MiB result on the I/O route and 8 MiB
    + one read on the worker route, which hands out one band of rows per step."""
    path = tmp_path / "big.h5"
    y = np.sin(np.arange(4096, dtype=np.float32) / 300.0)[:, None]
    x = np.cos(np.arange(4096, dtype=np.float32) / 200.0)[None, :] * 1000.0
    data = (y * x).astype(np.float32)
    write(path, "img", data, chunks=(512, 512), compression="gzip", compression_opts=1)
    handle = handles(path)
    img = image(slicer, handle, "/img")
    req = region_of(img, (0, 4096, 0, 4096), (2, 2))
    want = oracle(data, 2, 2, 0)
    for keep_rows in (True, False):
        spy.boxes.clear()
        spy.plan_peaks.clear()
        gc.collect()
        budget.reset_peaks()
        base = budget.used(READ_SCRATCH)
        values, parts, state, most = run_region(slicer, handle, img, req, keep_rows=keep_rows)
        peak = budget.peak(READ_SCRATCH) - base
        one_read = max(spy.plan_peaks)
        assert state.max_acc_pixels <= isc.IMAGE_ACC_MAX_PIXELS
        result = 2048 * 2048 * 4 if keep_rows else 0
        assert peak <= 8 * MiB + one_read + result, (keep_rows, peak, one_read)
        assert_same(values, want)
        if not keep_rows:
            band = 256  # 512 data rows of one chunk row at kr = 2
            assert most <= band
            assert all(p.values.shape[0] == band for p in parts)
            assert len(parts) == 8


def test_unwritten_tiles_are_never_read_in_regions(
    huge_sparse: Path,
    slicer: Slicer,
    handles: Callable[[Path], FileHandle],
    spy: ReadSpy,
) -> None:
    """A region across chunk rows 511-513 and columns 63-65 of ``/sparse`` (9 tiles, 3
    written): only the written ones are read, once each, on both routes and at 1:1; the rest
    is the fill (the region's offset, since it holds fill pixels)."""
    handle = handles(huge_sparse)
    img = image(slicer, handle, "/sparse")
    box = (511 * 1024 + 896, 513 * 1024 + 104, 63 * 1024 + 896, 65 * 1024 + 104)
    rows = np.arange(box[0], box[1])
    cols = np.arange(box[2], box[3])
    full = rows[:, None].astype(np.float64) + cols[None, :].astype(np.float64) * 2.0**-20
    tr, tc = (rows // 1024)[:, None], (cols // 1024)[None, :]
    written = ((tr == 511) & (tc == 63)) | ((tr == 512) & (tc == 64)) | ((tr == 513) & (tc == 65))
    full = np.where(written, full, -1.0)
    for k, keep in (((4, 4), True), ((1, 1), True), ((8, 2), False), ((1, 1), False)):
        spy.boxes.clear()
        req = region_of(img, box, k)
        values, _, state, _ = run_region(slicer, handle, img, req, keep_rows=keep)
        assert sorted(tiles_read(spy.boxes, (1024, 1024), (0, 1))) == [
            (511, 63), (512, 64), (513, 65),
        ]  # fmt: skip
        assert state.decode_bytes == 3 * 8 * MiB
        assert state.offset == -1.0
        assert_same(values, oracle(full, *k, -1.0))


def test_rgb_regions(zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]) -> None:
    handle = handles(zoo)
    img = image(slicer, handle, "/images/rgb")
    values = direct(zoo, img.path)
    for k, box in (
        ((1, 1), (10, 200, 3, 250)),
        ((3, 3), (30, 129, 0, 256)),
        ((2, 5), (0, 256, 5, 255)),
    ):
        req = region_of(img, box, k)
        for keep in (True, False):
            got, _, state, _ = run_region(slicer, handle, img, req, keep_rows=keep)
            r0, r1, c0, c1 = box
            np.testing.assert_array_equal(got, rgb_block_means(values[r0:r1, c0:c1], *k))
            assert state.offset == 0


def test_unsnapped_regions_and_clipping(
    zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    """A box not snapped to its factors still averages blocks starting at its first row and
    column (bands straddle the tiles); a box beyond the plane is clipped; an empty one is
    empty."""
    handle = handles(zoo)
    img = image(slicer, handle, "/images/large")
    values = direct(zoo, img.path)
    req = region_of(img, (101, 1700, 13, 2048), (4, 3))
    got, _, state, _ = run_region(slicer, handle, img, req, keep_rows=True)
    assert_same(got, oracle(values[101:1700, 13:2048], 4, 3, 0))
    req = region_of(img, (1500, 9000, 1900, 99_999), (2, 2))
    got, _, _, _ = run_region(slicer, handle, img, req, keep_rows=True)
    assert got.shape == (274, 74)
    assert_same(got, oracle(values[1500:, 1900:], 2, 2, 0))
    req = region_of(img, (500, 500, 0, 100), (1, 1))
    got, _, _, _ = run_region(slicer, handle, img, req, keep_rows=True)
    assert got.shape == (0, 100)
    del state


def test_region_results_and_parts_are_plain(
    zoo: Path, slicer: Slicer, handles: Callable[[Path], FileHandle]
) -> None:
    handle = handles(zoo)
    img = image(slicer, handle, "/images/large")
    req = region_of(img, (0, 1024, 0, 1024), (4, 4))
    _, parts, state, _ = run_region(slicer, handle, img, req, keep_rows=False)
    assert parts
    for part in parts:
        assert_plain(part, max_items=None)
        assert part.values.flags.c_contiguous
        assert part.values.base is None
    with pytest.raises(ValueError, match="closed"):
        isc.region_result(state, route="worker")


# ------------------------------------------------------------------------------ geometry
def test_cut_tile_overlaps_equal_brute_force() -> None:
    """``_Cut.tile_overlaps`` (the decode estimate of straddling cuts) against counting."""
    seeded = random.Random(23)
    for _ in range(400):
        lo = seeded.randrange(0, 500)
        hi = lo + seeded.randrange(0, 900)
        size = seeded.choice([0, 1, 2, 3, 7, 16, 48, 100])
        phase = seeded.randrange(0, max(1, size)) if size else 0
        tile = seeded.choice([1, 2, 5, 16, 33, 64])
        cut = isc._Cut(lo, hi, size, phase)
        brute = 0
        for j in range(cut.count):
            a, b = cut.piece(j)
            assert a < b
            brute += ceil_div(b, tile) - a // tile
        assert cut.tile_overlaps(tile) == brute, (lo, hi, size, phase, tile)


def test_decode_estimate(zoo: Path, huge_sparse: Path, slicer: Slicer,
                         handles: Callable[[Path], FileHandle]) -> None:  # fmt: skip
    """Written tiles × chunk bytes; unchunked: the box's bytes (a column window of a contiguous
    image too); without a tile record the chunks of the box, or its bytes."""
    handle = handles(zoo)
    gray = image(slicer, handle, "/images/gray")
    info = slicer.info(handle, gray.path)
    assert isc.decode_estimate(gray.tiles, info, 0, 512, 100, 110) == 512 * 10
    assert isc.decode_estimate(None, info, 0, 512, 100, 110, image=gray.shape) == 512 * 10
    zstd = image(slicer, handle, "/filters/zstd")
    zinfo = slicer.info(handle, zstd.path)
    full = isc.decode_estimate(None, zinfo, 0, 250, 0, 400, image=zstd.shape)
    assert full == 16 * 64 * 128 * 4
    assert isc.decode_estimate(zstd.tiles, zinfo, 0, 250, 0, 400) == full
    rgb = image(slicer, handle, "/images/rgb")
    rinfo = slicer.info(handle, rgb.path)
    assert isc.decode_estimate(rgb.tiles, rinfo, 0, 10, 0, 10) == 10 * 10 * 3
    handle = handles(huge_sparse)
    sparse = image(slicer, handle, "/sparse")
    sinfo = slicer.info(handle, sparse.path)
    assert isc.decode_estimate(sparse.tiles, sinfo, 0, SPARSE_SHAPE[0], 0, SPARSE_SHAPE[1]) == (
        12 * 8 * MiB
    )
    assert isc.decode_estimate(sparse.tiles, sinfo, 2048, 4096, 0, 4096) == 0


# ------------------------------------------------------------------------------ edge dtypes
def edge_data(name: str) -> tuple[Array, dict[str, Any]]:
    rng = np.random.default_rng(31)
    if name == "allnan":
        return np.full((100, 90), np.nan), {"chunks": (30, 30)}
    if name == "be_f8":
        return rng.standard_normal((80, 70)).astype(">f8"), {"chunks": (16, 32)}
    if name == "be_i2":
        return rng.integers(-3000, 3000, (80, 70)).astype(">i2"), {}
    if name == "u64_top":
        top = np.uint64(2**64 - 1) - rng.integers(0, 10**6, (70, 70)).astype(np.uint64)
        return top, {"chunks": (20, 20)}
    if name == "f16":
        return rng.standard_normal((66, 99)).astype(np.float16), {}
    if name == "bool":
        return rng.random((64, 65)) > 0.5, {"chunks": (10, 10)}
    if name == "enum":
        kind = h5py.enum_dtype({"A": 1, "B": 5, "C": 9}, basetype="i1")
        return rng.choice([1, 5, 9], (64, 64)).astype("i1"), {"dtype": kind}
    if name == "rgba":
        return rng.integers(0, 256, (90, 77, 4)).astype(np.uint8), {"chunks": (30, 30, 2)}
    if name == "infs":
        return np.array([[np.inf, -np.inf] * 32] * 64), {"chunks": (16, 16)}
    assert name == "class_3_rows"
    return rng.standard_normal((3, 500)), {}


@pytest.mark.parametrize(
    "name",
    ["allnan", "be_f8", "be_i2", "u64_top", "f16", "bool", "enum", "rgba", "infs", "class_3_rows"],
)
def test_edge_dtypes_and_shapes(
    tmp_path: Path, slicer: Slicer, handles: Callable[[Path], FileHandle], name: str
) -> None:
    """Overviews at 1:1 and reduced, and 1:1 / reduced regions on both routes, equal brute force
    for all-NaN, big-endian, uint64 near 2^64, float16, bool, enum, RGBA with channel-split
    chunks, ±Inf only, and a CLASS=IMAGE plane of 3 rows; the budget returns to its start."""
    path = tmp_path / "edge.h5"
    data, kw = edge_data(name)
    write(path, "img", data, **kw)
    if name == "class_3_rows":
        with h5py.File(path, "a") as f:
            f["img"].attrs.create("CLASS", np.bytes_("IMAGE"))
    handle = handles(path)
    img = image(slicer, handle, "/img")
    budget = slicer.budget
    start = budget.used(READ_SCRATCH)  # the BlockCache keeps what the 1:1 I/O regions read
    raw = direct(path, "/img")
    native = raw.astype(raw.dtype.newbyteorder("=")) if not raw.dtype.isnative else raw
    for factors in ((1, 1), (3, 2)):
        got = build(slicer, handle, img, spec_of(img, factors))
        out = reduced_shape(img.rows, img.cols, *factors)
        if img.channels:
            overview = assemble(got.every_part, (*out, img.channels))
            np.testing.assert_array_equal(overview, rgb_block_means(native, *factors))
        else:
            overview = assemble(got.every_part, out)
            agg = native.view(np.uint8) if native.dtype.kind == "b" else native
            want = oracle(agg, *factors, got.every_part[0].offset)
            assert_same(overview, want)
        for k in ((1, 1), (2, 3)):
            req = region_of(img, (0, img.rows, 0, img.cols), k)
            io, _, state, _ = run_region(slicer, handle, img, req, keep_rows=True)
            worker, _, _, _ = run_region(slicer, handle, img, req, keep_rows=False)
            if img.channels:
                np.testing.assert_array_equal(io, rgb_block_means(native, *k))
                np.testing.assert_array_equal(worker, io)
            elif k != (1, 1):
                assert_same(io, oracle(native, *k, state.offset or 0))
                assert_same(worker, io)
            else:
                np.testing.assert_array_equal(np.isnan(io), np.isnan(native.astype(np.float64)))
                np.testing.assert_array_equal(np.isnan(worker), np.isnan(io))
    assert budget.used(READ_SCRATCH) == start
    if name == "u64_top":
        assert isinstance(got.stats.max, int)
        assert got.stats.max == int(native.max())
    if name == "allnan":
        assert (got.stats.n_nan, got.stats.n_finite, got.every_part[0].offset) == (9000, 0, 0)

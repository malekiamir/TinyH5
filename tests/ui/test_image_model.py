"""``ui/image/model.py``: view rectangles, layers, levels across offsets, readout texts, the
default colormap and the per-dataset state LRU (Milestone 5a contract 4.4.1, 5.1, 8.2).

* :class:`ViewRect` and :class:`ImageLayer` validate and convert to Python numbers; a layer's
  ``value_at`` adds its offset back in Python arithmetic, so int64 near 1.7e18 and uint64 near
  2**64 read back exactly (review M2) and a mean of an offset image is the correctly rounded
  float.
* :class:`ImageLevels` across layers with different offsets (``for_layer``), built from
  absolute values (``absolute``), and its texts in each column kind.
* The readout matrix of 5.1 on real column specs (zoo dtypes): exact, reduced, approximate at
  1:1, RGB and RGBA, NaN, booleans and enums (their means as numbers), complex parts, number
  formats, rows up to 9,999,999,999.
* ``default_colormap`` (7 #4) and the ``ImageState`` LRU (32 entries, ``decoded_strings``, at
  most 4 KiB each, copies in and out).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from fractions import Fraction
from typing import Any, get_args

import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.fakes.plot_steps import column_specs_of
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import open_file
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB, measure_graph_bytes
from tinyh5.services import plot_axes as pa
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.image_types import ImageShape, image_shape
from tinyh5.services.settings import ImageColormap, ImageContrast
from tinyh5.ui.image import model
from tinyh5.ui.image.model import (
    COLORMAP_NAMES,
    COLORMAP_TEXTS,
    CONTRAST_MODES,
    CONTRAST_TEXTS,
    IMAGE_STATE_ENTRIES,
    IMAGE_STATE_ENTRY_MAX,
    READOUT_IDLE,
    ImageLayer,
    ImageLevels,
    ImageState,
    ImageViewState,
    ViewRect,
    default_colormap,
    readout_text,
    selected_readout_text,
)

PLAIN = NumberFormat()
GROUPED = NumberFormat(int_mode="grouped")
T_NS = 1_700_000_000_000_000_000  # a nanosecond time near 2023 (int64)
U64_TOP = 2**64 - 1

ZOO_COLUMNS = (
    "/dtypes/int8",
    "/dtypes/int16",
    "/dtypes/int64",
    "/dtypes/uint8",
    "/dtypes/uint16",
    "/dtypes/uint64",
    "/dtypes/float16",
    "/dtypes/float32",
    "/dtypes/float64",
    "/dtypes/bool",
    "/dtypes/enum_i1",
    "/dtypes/complex64",
    "/dtypes/bitfield8",
)
ZOO_INFOS = ("/images/gray", "/images/large", "/images/rgb", "/images/stack", "/dtypes/uint16")


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore) -> Iterator[tuple[dict[str, ColumnSpec], dict[str, NodeInfo]]]:
    """Column specs (every convention read) and NodeInfos of zoo datasets, by path."""
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    specs: dict[str, ColumnSpec] = {}
    infos: dict[str, NodeInfo] = {}
    try:
        with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
            for path in ZOO_COLUMNS:
                specs[path] = column_specs_of(handle, slicer, path)[0]
            for path in ZOO_INFOS:
                infos[path] = slicer.info(handle, path)
        yield specs, infos
    finally:
        slicer.close()


@pytest.fixture(scope="module")
def specs(zoo: tuple[dict[str, ColumnSpec], dict[str, NodeInfo]]) -> dict[str, ColumnSpec]:
    return zoo[0]


@pytest.fixture(scope="module")
def infos(zoo: tuple[dict[str, ColumnSpec], dict[str, NodeInfo]]) -> dict[str, NodeInfo]:
    return zoo[1]


def axis(specs: dict[str, ColumnSpec], name: str, part: Selector = Selector.VALUE) -> pa.AxisSpec:
    spec = specs[f"/dtypes/{name}"]
    if spec.kind == "complex" and part is Selector.VALUE:
        part = Selector.ABS
    return pa.axis_for(spec, part)


def gray(
    values: Any, *, r0: int = 0, c0: int = 0, kr: int = 1, kc: int = 1, offset: Any = 0
) -> ImageLayer:
    arr = np.asarray(values, dtype=np.float32)
    return ImageLayer(arr, None, r0, c0, kr, kc, offset, False)


# =============================================================================================
# names and texts
# =============================================================================================
def test_names_and_texts_are_exact() -> None:
    assert COLORMAP_NAMES == ("viridis", "magma", "gray", "diverging")
    assert get_args(model.ColormapName.__value__) == COLORMAP_NAMES == get_args(ImageColormap)
    assert CONTRAST_MODES == ("auto", "minmax", "visible", "custom")
    assert set(get_args(ImageContrast)) < set(CONTRAST_TEXTS)
    assert COLORMAP_TEXTS == {
        "viridis": "Viridis",
        "magma": "Magma",
        "gray": "Gray",
        "diverging": "Blue–White–Red",
    }
    assert CONTRAST_TEXTS == {
        "auto": "Auto (1–99 %)",
        "minmax": "Min to Max",
        "visible": "Visible Area",
        "custom": "Custom",
    }
    assert READOUT_IDLE == "Point at a pixel to read its value; click to select it."


# =============================================================================================
# ViewRect
# =============================================================================================
def test_view_rect_converts_orders_and_refuses_non_finite() -> None:
    rect = ViewRect(np.float32(5.5), 1, np.int64(10), 2.25)  # type: ignore[arg-type]
    assert (rect.r0, rect.r1, rect.c0, rect.c1) == (1.0, 5.5, 2.25, 10.0)
    assert all(type(v) is float for v in (rect.r0, rect.r1, rect.c0, rect.c1))
    assert (rect.height, rect.width) == (4.5, 7.75)
    assert ViewRect(0, 1e10, 0, 1e6).height == 1e10
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            ViewRect(0, bad, 0, 1)
    with pytest.raises(TypeError):
        ViewRect(0, "1", 0, 1)  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        rect.r0 = 3.0  # type: ignore[misc]


# =============================================================================================
# ImageLayer
# =============================================================================================
def test_layer_validation() -> None:
    values = np.zeros((4, 5), np.float32)
    layer = ImageLayer(
        values,
        np.zeros((4, 5), np.uint8),
        np.int64(3),  # type: ignore[arg-type]
        7,
        np.int32(2),  # type: ignore[arg-type]
        3,
        np.int64(9),  # type: ignore[arg-type]
        0,  # type: ignore[arg-type]
    )
    assert (layer.r0, layer.c0, layer.kr, layer.kc) == (3, 7, 2, 3)
    assert all(type(v) is int for v in (layer.r0, layer.c0, layer.kr, layer.kc, layer.offset))
    assert layer.rgb is False
    assert layer.shape == (4, 5)
    assert layer.data_rows() == (3, 11)
    assert layer.data_cols() == (7, 22)
    assert type(gray([[1.0]], offset=np.float64(1e9)).offset) is float
    rgb = ImageLayer(np.zeros((2, 3, 4), np.uint8), None, 0, 0, 1, 1, 5, True)
    assert rgb.offset == 0
    assert rgb.shape == (2, 3)
    bad: list[tuple[Any, ...]] = [
        (np.zeros((2, 2), np.float32), None, -1, 0, 1, 1, 0, False),
        (np.zeros((2, 2), np.float32), None, 0, 0, 0, 1, 0, False),
        (np.zeros((2, 2), np.float32), None, 0, 0, 1, 1, math.nan, False),
        (np.zeros((2, 2), np.float32), np.zeros((2, 3), np.uint8), 0, 0, 1, 1, 0, False),
        (np.zeros((2, 2), np.float32), np.zeros((2, 2), np.int8), 0, 0, 1, 1, 0, False),
        (np.zeros((2, 2), np.int32), None, 0, 0, 1, 1, 0, False),
        (np.zeros((2, 2, 3), np.float32), None, 0, 0, 1, 1, 0, True),
        (np.zeros((2, 2, 2), np.uint8), None, 0, 0, 1, 1, 0, True),
        (np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), np.uint8), 0, 0, 1, 1, 0, True),
    ]
    for args in bad:
        with pytest.raises((ValueError, TypeError)):
            ImageLayer(*args)
    with pytest.raises(TypeError):
        ImageLayer([[1.0]], None, 0, 0, 1, 1, 0, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ImageLayer(np.zeros((1, 1), np.float32), None, 0.5, 0, 1, 1, 0, False)  # type: ignore[arg-type]


def test_covers_and_value_at_map_data_pixels_to_blocks() -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    layer = gray(values, r0=10, c0=20, kr=3, kc=2, offset=100)
    assert layer.covers(10, 20)
    assert layer.covers(18, 27)
    assert not layer.covers(9, 20)
    assert not layer.covers(19, 20)
    assert not layer.covers(10, 19)
    assert not layer.covers(10, 28)
    for row in range(10, 19):
        for col in range(20, 28):
            expected = 100 + int(values[(row - 10) // 3, (col - 20) // 2])
            got = layer.value_at(row, col)
            assert got == expected
            assert type(got) is int
    with pytest.raises(IndexError):
        layer.value_at(19, 20)
    assert layer.value_at(np.int64(10), np.int64(20)) == 100  # type: ignore[arg-type]


def test_value_at_keeps_int64_and_uint64_exact_and_rounds_means_once() -> None:
    t = gray([[12345.0, -2.0], [0.5, np.nan]], offset=T_NS)
    assert t.value_at(0, 0) == T_NS + 12345
    assert t.value_at(0, 1) == T_NS - 2
    assert t.value_at(1, 0) == float(Fraction(T_NS) + Fraction(1, 2))
    assert type(t.value_at(1, 0)) is float
    assert math.isnan(t.value_at(1, 1))  # type: ignore[arg-type]
    u = gray([[-1.0, -1000.0], [0.0, np.inf]], offset=U64_TOP)
    assert u.value_at(0, 0) == U64_TOP - 1
    assert u.value_at(0, 1) == U64_TOP - 1000
    assert u.value_at(1, 0) == U64_TOP
    assert u.value_at(1, 1) == math.inf
    f = gray([[0.5, -0.25]], offset=1e9)
    assert f.value_at(0, 0) == 1e9 + 0.5
    assert type(f.value_at(0, 0)) is float
    assert f.value_at(0, 1) == 1e9 - 0.25
    z = gray([[3.0, 0.1]])  # float32 data: offset 0
    assert z.value_at(0, 0) == 3
    assert z.value_at(0, 1) == float(np.float32(0.1))
    rgba = ImageLayer(np.array([[[1, 2, 3, 4]]], np.uint8), None, 5, 6, 2, 2, 0, True)
    assert rgba.value_at(6, 7) == (1, 2, 3, 4)
    assert all(type(v) is int for v in rgba.value_at(5, 6))  # type: ignore[attr-defined]


# =============================================================================================
# ImageLevels
# =============================================================================================
def test_levels_validate_and_convert() -> None:
    levels = ImageLevels(np.int64(T_NS), np.float32(-3.5), 7)  # type: ignore[arg-type]
    assert levels.base == T_NS
    assert type(levels.base) is int
    assert (levels.lo, levels.hi) == (-3.5, 7.0)
    assert type(levels.hi) is float
    assert ImageLevels(0, 2.0, 2.0).lo == 2.0  # constant images: lo == hi is allowed
    with pytest.raises(ValueError, match="above"):
        ImageLevels(0, 2.0, 1.0)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            ImageLevels(0, bad, 1.0)
        with pytest.raises(ValueError, match="finite"):
            ImageLevels(bad, 0.0, 1.0)
    with pytest.raises(TypeError):
        ImageLevels("0", 0.0, 1.0)  # type: ignore[arg-type]


def test_levels_across_layers_with_different_offsets() -> None:
    """Levels of the image's base become each layer's residual levels exactly: the same
    absolute level maps to the same colour whatever the layer's offset (3.3, 4.4.1)."""
    levels = ImageLevels(T_NS, -100.0, 250.0)
    assert levels.for_layer(T_NS) == (-100.0, 250.0)
    assert levels.for_layer(T_NS + 1_000) == (-1100.0, -750.0)
    assert levels.for_layer(T_NS - 7) == (-93.0, 257.0)
    floats = ImageLevels(1e9, 0.25, 0.75)
    assert floats.for_layer(1e9 + 0.5) == (-0.25, 0.25)
    mixed = ImageLevels(0, 1.0, 2.0)
    assert mixed.for_layer(0.5) == (0.5, 1.5)
    top = ImageLevels(U64_TOP, -10.0, 0.0)
    assert top.for_layer(U64_TOP - 5) == (-5.0, 5.0)


def test_levels_from_absolute_values_are_exact() -> None:
    levels = ImageLevels.absolute(T_NS, T_NS - 3, T_NS + 1_000_000)
    assert (levels.base, levels.lo, levels.hi) == (T_NS, -3.0, 1_000_000.0)
    floats = ImageLevels.absolute(1e9, 1e9 + 0.5, 1e9 + 2.5)
    assert (floats.lo, floats.hi) == (0.5, 2.5)
    with pytest.raises(ValueError, match="above"):
        ImageLevels.absolute(0, 5, 1)


def test_level_texts_in_each_column_kind(specs: dict[str, ColumnSpec]) -> None:
    i64 = axis(specs, "int64")
    assert ImageLevels(T_NS, -3.4, 2.6).texts(i64, PLAIN) == (str(T_NS - 3), str(T_NS + 3))
    assert ImageLevels(T_NS, 0.0, 1.0).texts(i64, GROUPED)[0] == f"{T_NS:,}"
    u64 = axis(specs, "uint64")
    assert ImageLevels(U64_TOP, -10.0, 0.0).texts(u64, PLAIN) == (
        str(U64_TOP - 10),
        str(U64_TOP),
    )
    f32 = axis(specs, "float32")
    assert ImageLevels(0, float(np.float32(0.1)), 2.5).texts(f32, PLAIN) == ("0.1", "2.5")
    f64 = axis(specs, "float64")
    assert ImageLevels(1e9, 0.5, 2.0).texts(f64, PLAIN) == ("1000000000.5", "1000000002.0")
    b = axis(specs, "bool")
    assert ImageLevels(0, 0.2, 0.9).texts(b, PLAIN) == ("False", "True")
    c64 = axis(specs, "complex64")
    lo, hi = ImageLevels(0, 0.0, 1.5).texts(c64, PLAIN)
    assert lo.startswith("|z| ")
    assert hi == "|z| 1.5"


# =============================================================================================
# readout texts (5.1)
# =============================================================================================
def test_readout_text_matrix(specs: dict[str, ColumnSpec]) -> None:
    i16 = axis(specs, "int16")
    f64 = axis(specs, "float64")
    f32 = axis(specs, "float32")
    i64 = axis(specs, "int64")
    u64 = axis(specs, "uint64")
    b = axis(specs, "bool")
    e = axis(specs, "enum_i1")
    c64 = axis(specs, "complex64")
    bits = axis(specs, "bitfield8")

    def text(row: int, col: int, value: object, ax: pa.AxisSpec, **kw: Any) -> str:
        opts: dict[str, Any] = {"exact": True, "kr": 1, "kc": 1, "fmt": PLAIN, "rgb": False}
        opts.update(kw)
        return readout_text(row, col, value, axis=ax, **opts)

    assert text(1, 2, -5, i16) == "Row 1 · Column 2 · -5"
    assert text(9_999_999_999, 999_999, 7, i16) == "Row 9,999,999,999 · Column 999,999 · 7"
    assert text(3, 4, 2.5, f64, exact=False, kr=4, kc=2) == (
        "Row 3 · Column 4 · ≈ 2.5 (mean of 4 × 2 pixels)"
    )
    assert text(3, 4, 1e9 + 0.5, f64, exact=False) == "Row 3 · Column 4 · ≈ 1000000000.5"
    assert text(0, 0, 2.0, i16, exact=False, kr=1_024, kc=8_388_608) == (
        "Row 0 · Column 0 · ≈ 2 (mean of 1,024 × 8,388,608 pixels)"
    )
    assert text(0, 0, 2.25, i16, exact=False, kr=2, kc=2).endswith("≈ 2.25 (mean of 2 × 2 pixels)")
    assert text(0, 0, float(np.float32(0.1)), f32) == "Row 0 · Column 0 · 0.1"
    assert text(0, 0, math.nan, f64) == "Row 0 · Column 0 · NaN"
    assert text(0, 0, math.nan, i16, exact=False, kr=2, kc=2) == (
        "Row 0 · Column 0 · ≈ NaN (mean of 2 × 2 pixels)"
    )
    assert text(0, 0, math.inf, f64).endswith("· Inf")
    assert text(0, 0, -math.inf, b).endswith("· -Inf")
    assert text(0, 0, T_NS + 12_345, i64) == f"Row 0 · Column 0 · {T_NS + 12_345}"
    assert text(0, 0, T_NS + 12_345, i64, fmt=GROUPED).endswith(f"{T_NS + 12_345:,}")
    assert text(0, 0, U64_TOP, u64).endswith(str(U64_TOP))
    assert text(0, 0, 1, b).endswith("· True")
    assert text(0, 0, 0, b).endswith("· False")
    assert text(0, 0, 0.5, b, exact=False, kr=2, kc=1).endswith("≈ 0.5 (mean of 2 × 1 pixels)")
    labels = specs["/dtypes/enum_i1"].labels or {}
    value, label = next(iter(labels.items()))
    assert text(0, 0, value, e).endswith(f"· {label} ({value})")
    assert text(0, 0, float(value), e, exact=False, kr=2, kc=2).endswith(
        f"≈ {float(value)} (mean of 2 × 2 pixels)"
    )
    assert text(0, 0, 1.5, c64) == "Row 0 · Column 0 · |z| 1.5"
    assert text(0, 0, 255, bits) == "Row 0 · Column 0 · 0xff"
    rgb = text(5, 6, (1, 2, 3), i16, rgb=True)
    assert rgb == "Row 5 · Column 6 · R 1 · G 2 · B 3"
    assert text(5, 6, (1, 2, 3, 4), i16, rgb=True).endswith("R 1 · G 2 · B 3 · A 4")
    assert text(5, 6, (1, 2, 3), i16, rgb=True, exact=False, kr=2, kc=2) == (
        "Row 5 · Column 6 · ≈ R 1 · G 2 · B 3 (mean of 2 × 2 pixels)"
    )
    with pytest.raises(ValueError, match="channel"):
        text(0, 0, 5, i16, rgb=True)
    assert selected_readout_text(7, 8, -3, axis=i16, fmt=PLAIN, rgb=False) == (
        "Selected: Row 7 · Column 8 · -3"
    )
    assert selected_readout_text(7, 8, (9, 8, 7), axis=i16, fmt=PLAIN, rgb=True) == (
        "Selected: Row 7 · Column 8 · R 9 · G 8 · B 7"
    )


def test_readouts_of_layers_are_exact_at_one_to_one(specs: dict[str, ColumnSpec]) -> None:
    """A layer's value goes straight into the readout: int64 nanosecond times and uint64 near
    2**64 at 1:1 read back exactly (the controller's exactness rule picks ``exact``)."""
    t = gray([[3.0, -7.0]], offset=T_NS)
    i64 = axis(specs, "int64")
    value = t.value_at(0, 1)
    assert readout_text(0, 1, value, exact=True, kr=1, kc=1, axis=i64, fmt=PLAIN, rgb=False) == (
        f"Row 0 · Column 1 · {T_NS - 7}"
    )
    u = gray([[0.0]], offset=U64_TOP)
    u64 = axis(specs, "uint64")
    assert readout_text(
        0, 0, u.value_at(0, 0), exact=True, kr=1, kc=1, axis=u64, fmt=PLAIN, rgb=False
    ).endswith(str(U64_TOP))


def test_readouts_raise_no_warning(specs: dict[str, ColumnSpec]) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ("float16", "uint8", "int8", "float32"):
            ax = axis(specs, name)
            for value in (U64_TOP, -(2**70), 1e300, math.nan, 0.5):
                readout_text(0, 0, value, exact=False, kr=2, kc=2, axis=ax, fmt=PLAIN, rgb=False)
                ImageLevels(0, 0.0, 1e30).texts(ax, PLAIN)


# =============================================================================================
# default colormap (7 #4)
# =============================================================================================
def test_default_colormap(infos: dict[str, NodeInfo]) -> None:
    for path in ("/images/gray", "/images/large"):  # CLASS="IMAGE" uint8
        info = infos[path]
        shape = image_shape(info)
        assert isinstance(shape, ImageShape)
        assert default_colormap(info, shape, "magma") == "gray"
    stack = infos["/images/stack"]  # int16 without CLASS
    shape = image_shape(stack)
    assert isinstance(shape, ImageShape)
    assert default_colormap(stack, shape, "viridis") == "viridis"
    assert default_colormap(stack, shape, "diverging") == "diverging"
    u16 = infos["/dtypes/uint16"]
    assert default_colormap(u16, ImageShape("gray", 0, 1, None, ()), "viridis") == "gray"
    rgb = infos["/images/rgb"]
    shape = image_shape(rgb)
    assert isinstance(shape, ImageShape)
    assert shape.kind == "rgb"
    assert default_colormap(rgb, shape, "magma") == "magma"
    with pytest.raises(ValueError, match="colormap"):
        default_colormap(stack, ImageShape("gray", 0, 1, None, ()), "jet")  # type: ignore[arg-type]


# =============================================================================================
# per-dataset state
# =============================================================================================
def view_state(**changes: Any) -> ImageViewState:
    state = ImageViewState(
        "viridis",
        "auto",
        ImageLevels(T_NS, -3.5, 12.25),
        ViewRect(0, 1e10, 0, 1e6),
        (3, 0, 0),
        Selector.ABS,
        True,
        None,
    )
    return dataclasses.replace(state, **changes)


def test_view_state_validates() -> None:
    state = view_state(index=(np.int64(2), 0, 0), square=1)
    assert state.index == (2, 0, 0)
    assert type(state.index[0]) is int
    assert state.square is True
    assert view_state(part="real").part is Selector.REAL
    with pytest.raises(ValueError, match="colormap"):
        view_state(colormap="jet")
    with pytest.raises(ValueError, match="contrast"):
        view_state(contrast="manual")
    with pytest.raises(TypeError):
        view_state(levels=(0.0, 1.0))
    with pytest.raises(TypeError):
        view_state(rect=(0.0, 1.0, 0.0, 1.0))
    assert measure_graph_bytes(view_state()) <= IMAGE_STATE_ENTRY_MAX


def test_image_state_is_a_32_entry_lru_charged_in_decoded_strings() -> None:
    budget = MemoryBudget(256 * MiB)
    store = ImageState(budget)
    assert IMAGE_STATE_ENTRIES == 32
    for k in range(40):
        store.put((1, 0, f"/d{k}"), view_state(index=(k, 0, 0)))
        assert budget.used(DECODED_STRINGS) == store.nbytes
    assert len(store) == 32
    assert store.get((1, 0, "/d0")) is None
    assert store.get((1, 0, "/d7")) is None
    first = store.get((1, 0, "/d8"))  # marked as recently used
    assert first is not None
    assert first.index == (8, 0, 0)
    store.put((1, 0, "/new"), view_state())
    assert (1, 0, "/d8") in store
    assert (1, 0, "/d9") not in store
    assert store.keys()[-2:] == [(1, 0, "/d8"), (1, 0, "/new")]
    store.drop_file(1)
    assert len(store) == 0
    assert budget.used(DECODED_STRINGS) == 0


def test_image_state_copies_and_replaces() -> None:
    budget = MemoryBudget(256 * MiB)
    store = ImageState(budget)
    state = view_state()
    store.put((np.int64(2), np.int64(1), "/x"), state)  # type: ignore[arg-type]
    state.colormap = "magma"  # the caller's later change never reaches the saved state
    got = store.get((2, 1, "/x"))
    assert got is not None
    assert got.colormap == "viridis"
    got.colorbar = False
    again = store.get((2, 1, "/x"))
    assert again is not None
    assert again.colorbar is True
    store.put((2, 1, "/x"), view_state(colormap="gray"))
    assert len(store) == 1
    saved = store.get((2, 1, "/x"))
    assert saved is not None
    assert saved.colormap == "gray"
    store.put((3, 0, "/y"), view_state())
    store.drop_file(2)
    assert store.keys() == [(3, 0, "/y")]
    store.release()
    assert len(store) == 0
    assert budget.used(DECODED_STRINGS) == 0


def test_image_state_evicts_on_a_refused_charge_and_skips_large_entries() -> None:
    budget = MemoryBudget(256 * MiB)
    limit = budget.limit(DECODED_STRINGS)
    store = ImageState(budget)
    one = measure_graph_bytes(view_state())
    other = budget.reserve(DECODED_STRINGS, limit - 3 * one - one // 2)  # room for 3 entries
    try:
        for k in range(5):
            store.put((1, 0, f"/d{k}"), view_state())
        assert store.keys() == [(1, 0, "/d2"), (1, 0, "/d3"), (1, 0, "/d4")]
        assert budget.used(DECODED_STRINGS) <= limit
        store.release()
        assert other.grow(budget.available(DECODED_STRINGS))
        store.put((1, 0, "/full"), view_state())
        assert len(store) == 0  # the account is full of other holders: not kept
    finally:
        other.release()
    big = view_state(index=tuple(range(400)))
    assert measure_graph_bytes(big) > IMAGE_STATE_ENTRY_MAX
    store.put((1, 0, "/big"), big)
    assert len(store) == 0
    assert budget.used(DECODED_STRINGS) == 0

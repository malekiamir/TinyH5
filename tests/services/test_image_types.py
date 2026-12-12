"""``services.image_types`` (Milestone 5a contract 4.2.1, 5.1, 8.1.2).

* **Golden table:** ``image_shape`` over every dataset of every ci fixture gives exactly the 28
  datasets of 1.1 (the three ``CLASS="IMAGE"`` images as gray, gray and rgb, ``/images/stack`` a
  stack with slider dimension 0, the rest gray) and ``None`` for every other one.
* tmp files: each 5.1 reason text, RGBA, a 4-D stack (two slider dimensions), a 3-D ``uint8``
  (…, 3) under 64 pixels (RGB), a ``CLASS="IMAGE"`` ``uint16`` (H, W, 3) (a stack of planes
  (0, 1) with a slider on dimension 2), a 4-D (N, H, W, 3) (``None``), ``CLASS`` on a compound.
* Every payload (``RegionPart`` included) pickles, also into a fresh interpreter without Qt,
  and passes ``check_plain(max_items=None)``; positions become Python ints, image arrays are
  owned float32 residuals or uint8 colours.
"""

from __future__ import annotations

import dataclasses
import pickle
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import REPO_ROOT, FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, inspect_node
from tinyh5.core.slicer import PlaneTiles
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import MiB
from tinyh5.services import image_types as it
from tinyh5.services.colspec import column_specs
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.image_types import ImageShape, image_shape
from tinyh5.services.plot_axes import AxisSpec
from tinyh5.services.requests import ViewKey

pytestmark = pytest.mark.filterwarnings("error")

VIEW: ViewKey = it.IMAGE_VIEW
CI_FIXTURES = (
    "bad",
    "big_table",
    "huge_contig",
    "huge_sparse",
    "pandas_store",
    "wide_group",
    "zoo",
)
GRAY = ImageShape("gray", 0, 1, None, ())

#: 1.1's 28 datasets (file, path) and their shapes.
GOLDEN: dict[tuple[str, str], ImageShape] = {
    ("huge_contig.h5", "/contig_2d_400g"): GRAY,
    ("huge_sparse.h5", "/bigchunk_128m"): GRAY,
    ("huge_sparse.h5", "/bigchunk_2g"): GRAY,
    ("huge_sparse.h5", "/grid_1e10x1e6"): GRAY,
    ("huge_sparse.h5", "/sparse"): GRAY,
    ("pandas_store.h5", "/native/carray"): GRAY,
    **{
        ("zoo.h5", f"/filters/{name}"): GRAY
        for name in (
            "bitshuffle",
            "blosc",
            "blosc2",
            "bzip2",
            "fcidecomp",
            "htj2k",
            "lz4",
            "lzf",
            "sperr",
            "stacked_shuffle_zstd_gzip",
            "sz",
            "sz3",
            "zfp_accuracy",
            "zfp_rate",
            "zstd",
        )
    },
    ("zoo.h5", "/images/gray"): GRAY,
    ("zoo.h5", "/images/large"): GRAY,
    ("zoo.h5", "/images/rgb"): ImageShape("rgb", 0, 1, 2, ()),
    ("zoo.h5", "/images/stack"): ImageShape("stack", 1, 2, None, (0,)),
    ("zoo.h5", "/layouts/chunked_all_builtin"): GRAY,
    ("zoo.h5", "/layouts/chunked_nbit"): GRAY,
    ("zoo.h5", "/layouts/contiguous"): GRAY,
}


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


def _dataset_paths(path: str) -> list[str]:
    try:
        with h5py.File(path, "r") as f:
            found: list[str] = []
            f.visititems(
                lambda name, obj: (
                    found.append("/" + name) if isinstance(obj, h5py.Dataset) else None
                )
            )
            return found
    except (OSError, RuntimeError, KeyError):
        return []  # not HDF5, or damaged beyond a walk (the bad fixtures)


def test_golden_table_over_every_ci_fixture(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    assert len(GOLDEN) == 28
    files = sorted(
        str(fixtures.root / filename)
        for name in CI_FIXTURES
        for filename in fixtures.entry(name)["files"]  # generated when needed
    )
    found: dict[tuple[str, str], ImageShape | str] = {}
    walked = 0
    for path in files:
        datasets = _dataset_paths(path)
        if not datasets:
            continue
        with open_file(path, budget) as handle:
            for dataset in datasets:
                walked += 1
                shape = image_shape(inspect_node(handle, dataset))
                if shape is not None:
                    found[(Path(path).name, dataset)] = shape
    assert walked >= 300
    assert found == GOLDEN
    assert ("zoo.h5", "/vds/good") not in found  # 400 × 50
    assert ("zoo.h5", "/netcdf/temperature") not in found
    assert ("zoo.h5", "/shapes/five_d") not in found
    assert ("zoo.h5", "/shapes/compound_2d") not in found


# ------------------------------------------------------------------------------ tmp files
@pytest.fixture(scope="module")
def odd(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, NodeInfo]]:
    path = tmp_path_factory.mktemp("images") / "odd.h5"
    record = np.dtype([("a", "<f4"), ("b", "<i2")])
    with h5py.File(path, "w") as f:
        made: dict[str, Any] = {
            "null": f.create_dataset("null", data=h5py.Empty("<f4")),
            "scalar": f.create_dataset("scalar", data=np.float32(1.0)),
            "rank1": f.create_dataset("rank1", data=np.zeros(100, "u1")),
            "rank4": f.create_dataset("rank4", data=np.zeros((2, 2, 64, 64), "u1")),
            "text": f.create_dataset("text", data=np.full((70, 70), b"ab", "S2")),
            "vlen_text": f.create_dataset("vlen_text", shape=(70, 70), dtype=h5py.string_dtype()),
            "compound": f.create_dataset("compound", shape=(70, 70), dtype=record),
            "opaque": f.create_dataset("opaque", shape=(70, 70), dtype=np.dtype("V4")),
            "refs": f.create_dataset("refs", shape=(70, 70), dtype=h5py.ref_dtype),
            "times": f.create_dataset(
                "times", shape=(70, 70), dtype=h5py.opaque_dtype(np.dtype("M8[ns]"))
            ),
            "zero_gray": f.create_dataset("zero_gray", shape=(0, 70), dtype="<f4"),
            "zero_rgb": f.create_dataset("zero_rgb", shape=(0, 5, 3), dtype="u1"),
            "gray": f.create_dataset("gray", shape=(70, 80), dtype="<f8"),
            "small_gray": f.create_dataset("small_gray", shape=(2, 3), dtype="<f8"),
            "rgb": f.create_dataset("rgb", shape=(70, 80, 3), dtype="u1"),
            "rgba": f.create_dataset("rgba", shape=(70, 80, 4), dtype="u1"),
            "u16_rgb": f.create_dataset("u16_rgb", shape=(70, 80, 3), dtype="<u2"),
            "stack3": f.create_dataset("stack3", shape=(5, 70, 80), dtype=">i4"),
            "enum": f.create_dataset(
                "enum", shape=(70, 70), dtype=h5py.enum_dtype({"a": 0, "b": 1}, basetype="u1")
            ),
            "bool": f.create_dataset("bool", shape=(70, 70), dtype=bool),
            "complex": f.create_dataset("complex", shape=(70, 70), dtype="<c8"),
        }
        for dataset in made.values():
            dataset.attrs["CLASS"] = np.bytes_(b"IMAGE")  # fixed-length, as the spec writes it
        plain: dict[str, Any] = {
            "p_gray": ((64, 64), "<f4"),
            "p_narrow": ((64, 63), "<f4"),
            "p_rgb_small": ((5, 7, 3), "u1"),
            "p_rgba": ((70, 80, 4), "u1"),
            "p_rgb_i8": ((70, 80, 3), "i1"),
            "p_stack4": ((2, 3, 64, 65), "<f4"),
            "p_stack_small": ((5, 64, 63), "<f4"),
            "p_color_stack": ((4, 70, 80, 3), "u1"),
            "p_zero_stack": ((0, 64, 64), "<f4"),
            "p_rgb_like_stack": ((3, 64, 64), "u1"),
            "p_text": ((70, 70), "S4"),
            "p_compound": ((70, 70), record),
            "p_bool": ((64, 64), bool),
            "p_complex": ((64, 64), "<c16"),
        }
        for name, (shape, dtype) in plain.items():
            f.create_dataset(name, shape=shape, dtype=dtype)
        f["p_vlen_class"] = np.zeros((70, 70), "u1")
        f["p_vlen_class"].attrs["CLASS"] = "IMAGE"  # variable-length: not recognised (cut 1.3 #4)
        f.create_group("group").attrs["CLASS"] = np.bytes_(b"IMAGE")
        f["dangling"] = h5py.SoftLink("/nowhere")
        names = [*made, *plain, "p_vlen_class", "group", "dangling"]
    with LocalH5File(path, MemoryBudget(256 * MiB)) as handle:
        yield {name: inspect_node(handle, f"/{name}") for name in names}


NOT_NUMERIC = {
    "text": "text",
    "vlen_text": "text",
    "compound": "compound records",
    "opaque": "opaque bytes",
    "refs": "object references",
    "times": "times",
}


def test_marked_images_that_cannot_be_shown_give_their_5_1_text(
    odd: dict[str, NodeInfo],
) -> None:
    prefix = "This dataset is marked as an image (CLASS=IMAGE) but "
    assert image_shape(odd["null"]) == prefix + "has a null dataspace: no pixels."
    assert image_shape(odd["scalar"]) == prefix + "holds a single value."
    assert image_shape(odd["rank1"]) == prefix + "has 1 dimensions; images need 2 or 3."
    assert image_shape(odd["rank4"]) == prefix + "has 4 dimensions; images need 2 or 3."
    for name, kind in NOT_NUMERIC.items():
        assert image_shape(odd[name]) == (
            f"Its values are {kind}. Images need numbers, booleans or enums."
        ), name
    assert image_shape(odd["zero_gray"]) == "This image has no pixels (shape 0 × 70)."
    assert image_shape(odd["zero_rgb"]) == "This image has no pixels (shape 0 × 5 × 3)."
    assert it.zero_size_text((0, 1_000_000)) == "This image has no pixels (shape 0 × 1,000,000)."


def test_marked_images_that_can_be_shown(odd: dict[str, NodeInfo]) -> None:
    assert image_shape(odd["gray"]) == GRAY
    assert image_shape(odd["small_gray"]) == GRAY  # CLASS needs no minimum side
    assert image_shape(odd["rgb"]) == ImageShape("rgb", 0, 1, 2, ())
    assert image_shape(odd["rgba"]) == ImageShape("rgba", 0, 1, 2, ())
    assert image_shape(odd["u16_rgb"]) == ImageShape("stack", 0, 1, None, (2,))
    assert image_shape(odd["stack3"]) == ImageShape("stack", 1, 2, None, (0,))
    for name in ("enum", "bool", "complex"):
        assert image_shape(odd[name]) == GRAY, name


def test_unmarked_datasets_by_shape(odd: dict[str, NodeInfo]) -> None:
    assert image_shape(odd["p_gray"]) == GRAY
    assert image_shape(odd["p_narrow"]) is None
    assert image_shape(odd["p_rgb_small"]) == ImageShape("rgb", 0, 1, 2, ())
    assert image_shape(odd["p_rgba"]) == ImageShape("rgba", 0, 1, 2, ())
    assert image_shape(odd["p_rgb_i8"]) is None  # int8, not uint8, and not a stack
    assert image_shape(odd["p_stack4"]) == ImageShape("stack", 2, 3, None, (0, 1))
    assert image_shape(odd["p_stack_small"]) is None
    assert image_shape(odd["p_color_stack"]) is None  # 4-D (N, H, W, 3): cut 1.3 #3
    assert image_shape(odd["p_zero_stack"]) == "This image has no pixels (shape 0 × 64 × 64)."
    assert image_shape(odd["p_rgb_like_stack"]) == ImageShape("stack", 1, 2, None, (0,))
    assert image_shape(odd["p_text"]) is None
    assert image_shape(odd["p_compound"]) is None
    assert image_shape(odd["p_bool"]) == GRAY
    assert image_shape(odd["p_complex"]) == GRAY
    assert odd["p_vlen_class"].class_name is None
    assert image_shape(odd["p_vlen_class"]) == GRAY  # by shape (cut 1.3 #4)
    assert image_shape(odd["group"]) is None
    assert image_shape(odd["dangling"]) is None


def test_image_shape_record_checks() -> None:
    assert ImageShape("stack", np.int64(1), 2, None, [0]).slider_dims == (0,)  # type: ignore[arg-type]
    bad: list[tuple[Any, ...]] = [
        ("photo", 0, 1, None, ()),
        ("gray", 0, 0, None, ()),
        ("rgb", 0, 1, None, ()),
        ("gray", 0, 1, 2, ()),
        ("stack", 1, 2, None, (1,)),
        ("stack", 1, 2, None, (-1,)),
    ]
    for args in bad:
        with pytest.raises((TypeError, ValueError)):
            ImageShape(*args)


# ------------------------------------------------------------------------------- payloads
def _stats(*, exact: bool) -> ColumnStats:
    return ColumnStats(
        rows=10**10,
        scanned_rows=10**10 if exact else 5,
        n_finite=5,
        n_nan=1,
        n_posinf=0,
        n_neginf=0,
        min=2**63 + 1,
        max=2**64 - 1,
        mean=1.5e19,
        std=2.0,
        exact=exact,
    )


def _error() -> ErrorInfo:
    return ErrorInfo("BudgetExceededError", "Not enough memory.", None, "", "", internal=False)


def payloads(info: NodeInfo) -> list[Any]:
    spec = column_specs(info, {}, {})[0]
    tiles = PlaneTiles(
        10**10,
        10**6,
        1024,
        1024,
        np.array([[0, 0], [9_765_624, 976]]),
        np.int64(-1),
        "chunked",
        8 * MiB,
        8,
        True,
    )
    shape = GRAY
    residuals = np.arange(12, dtype=np.float32).reshape(3, 4)
    colours = np.zeros((2, 3, 4), dtype=np.uint8)
    part = it.OverviewPart(
        VIEW,
        3,
        9,
        np.int64(4),  # type: ignore[arg-type]
        residuals,
        1_700_000_000_000_000_000,
        2**40,
        10**10,
        _stats(exact=False),
        4242,
    )
    done = it.OverviewDone(VIEW, 3, 9, (part,), _stats(exact=True), 10**10, 12.5)
    return [
        it.ImageRequest(VIEW, 3, 1, "/grid", shape, (0, 0), Selector.ABS, 1 << 21),
        it.ImageOpened(
            VIEW,
            3,
            1,
            "/grid",
            info,
            shape,
            (0, 0),
            Selector.VALUE,
            spec,
            AxisSpec("integer", "Value"),
            10**10,
            10**6,
            0,
            (2**23, 2**10),
            False,
            "constant",
            0,
            tiles,
            np.zeros((1193, 977), dtype=np.float32),
            -1,
            _stats(exact=True),
            (),
            4096,
        ),
        it.OverviewSpec(
            VIEW,
            3,
            9,
            "/grid",
            shape,
            (0, 0),
            Selector.VALUE,
            10**10,
            10**6,
            0,
            (2**23, 2**10),
            it.OVERVIEW_PARTIAL_MS,
        ),
        part,
        done,
        it.RegionRequest(
            ("image-region", 0),
            3,
            17,
            1,
            "/grid",
            shape,
            (0, 0),
            Selector.VALUE,
            9_999_999_000,
            10**10,
            0,
            1024,
            2,
            2,
            None,
        ),
        it.RegionPart(("image-region", 0), 3, 17, 0, colours, 0),
        it.RegionResult(("image-region", 0), 3, 17, 0, 8, 0, 6, 2, 2, residuals, 2.5, "io", 512),
        it.PixelRequest(VIEW, 3, 1, "/rgb", (5, 7, 0), 3, Selector.VALUE),
        it.PixelValue(VIEW, 3, (5, 7, 0), (1, 2, 3)),
        it.ImageFailed(VIEW, 3, "overview", _error()),
        it.ImageUpdate(VIEW, 3, 9, part, None, "building"),
    ]


def roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301  (our own bytes)


@pytest.fixture(scope="module")
def grid_info(fixtures: FixtureStore, budget: MemoryBudget) -> NodeInfo:
    with open_file(fixtures.path("huge_sparse", "huge_sparse.h5"), budget) as handle:
        return inspect_node(handle, "/grid_1e10x1e6")


def test_every_payload_is_plain_and_pickles(grid_info: NodeInfo) -> None:
    values = payloads(grid_info)
    classes = {
        getattr(it, name)
        for name in it.__all__
        if isinstance(getattr(it, name), type) and dataclasses.is_dataclass(getattr(it, name))
    }
    assert {type(v) for v in values} | {ImageShape} == classes
    for value in values:
        assert_plain(value, max_items=None)
        back = roundtrip(value)
        assert isinstance(back, type(value))
        for field in dataclasses.fields(value):
            a, b = getattr(value, field.name), getattr(back, field.name)
            if isinstance(a, np.ndarray):
                assert a.dtype == b.dtype
                assert np.array_equal(a, b)
            elif isinstance(a, (PlaneTiles, NodeInfo, it.OverviewPart)) or field.name == "parts":
                assert type(a) is type(b)
            else:
                assert a == b, (type(value).__name__, field.name)
    assert_plain(values, max_items=None)


def test_records_convert_positions_and_own_their_arrays() -> None:
    base = np.arange(40, dtype=np.float32).reshape(5, 8)
    view = base[1:4, ::2]  # strided view of a larger buffer
    part = it.RegionPart(("image-region", np.int64(0)), np.int32(2), np.uint64(7), 0, view, 5)  # type: ignore[arg-type]
    assert part.view == ("image-region", 0)
    assert type(part.view[1]) is int
    assert type(part.gen) is int
    assert type(part.seq) is int
    assert part.values.flags.c_contiguous
    assert part.values.base is None
    assert np.array_equal(part.values, view)
    assert type(part.offset) is int
    loose: Any = it  # NumPy numbers and loose sequences where the records annotate ints
    result = loose.RegionResult(
        VIEW, 1, 2, 0, 4, 0, 4, 2, 2, None, np.float64(0.5), "worker", np.int64(10)
    )
    assert result.values is None
    assert type(result.offset) is float
    assert type(result.decode_bytes) is int
    request = loose.RegionRequest(
        VIEW, 1, 2, 3, "/x", GRAY, [np.int64(0), 0], "real", 0, 4, 0, 4, 1, 1, np.uint64(2**63)
    )
    assert request.index == (0, 0)
    assert request.part is Selector.REAL
    assert request.offset == 2**63
    assert type(request.offset) is int
    swapped = it.RegionPart(VIEW, 1, 2, 0, np.ones((2, 2), dtype=">f4"), 0)
    assert swapped.values.dtype == np.float32
    assert swapped.values.dtype.isnative
    assert swapped.values.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    with pytest.raises(TypeError):
        it.RegionPart(VIEW, 1, 2, 0, np.zeros((2, 2)), 0)  # float64: not a residual layer
    with pytest.raises(ValueError, match="colour"):
        it.RegionPart(VIEW, 1, 2, 0, np.zeros((2, 2), dtype=np.uint8), 0)
    with pytest.raises(ValueError, match="2-D"):
        it.RegionPart(VIEW, 1, 2, 0, np.zeros(4, dtype=np.float32), 0)
    with pytest.raises(TypeError):
        it.RegionPart(VIEW, 1.0, 2, 0, np.zeros((2, 2), dtype=np.float32), 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        it.RegionPart(VIEW, 1, 2, 0, np.zeros((2, 2), dtype=np.float32), float("nan"))
    with pytest.raises(ValueError, match="reversed"):
        it.RegionRequest(VIEW, 1, 2, 3, "/x", GRAY, (0, 0), "value", 5, 4, 0, 4, 1, 1, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 1"):
        it.RegionRequest(VIEW, 1, 2, 3, "/x", GRAY, (0, 0), "value", 0, 4, 0, 4, 0, 1, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="route"):
        it.RegionResult(VIEW, 1, 2, 0, 4, 0, 4, 2, 2, None, 0, "disk", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phase"):
        it.ImageUpdate(VIEW, 1, 2, None, None, "done")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="op"):
        it.ImageFailed(VIEW, 1, "paint", _error())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overview_max_pixels"):
        it.ImageRequest(VIEW, 1, 1, "/x", GRAY, (0, 0), Selector.VALUE, 0)
    with pytest.raises(ValueError, match="partial_ms"):
        it.OverviewSpec(VIEW, 1, 1, "/x", GRAY, (0, 0), "value", 4, 4, 0, (1, 1), -1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="factors"):
        it.OverviewSpec(VIEW, 1, 1, "/x", GRAY, (0, 0), "value", 4, 4, 0, (0, 1), 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="valid Selector"):
        it.ImageRequest(VIEW, 1, 1, "/x", GRAY, (0, 0), "magnitude", 1)  # type: ignore[arg-type]


def test_payloads_unpickle_in_a_fresh_process_without_qt(
    grid_info: NodeInfo, tmp_path: Path
) -> None:
    blob = tmp_path / "images.pickle"
    blob.write_bytes(pickle.dumps(payloads(grid_info), protocol=pickle.HIGHEST_PROTOCOL))
    code = (
        "import pickle, sys\n"
        f"objs = pickle.loads(open({str(blob)!r}, 'rb').read())\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6', "
        "'pyqtgraph'))\n"
        "print(len(objs), type(objs[6]).__name__, objs[6].values.dtype, qt)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "12 RegionPart uint8 []"

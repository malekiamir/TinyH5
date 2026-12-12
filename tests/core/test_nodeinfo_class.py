"""``NodeInfo.class_name`` (Milestone 5a contract 4.1.2, 8.1.1).

The ``CLASS`` attribute is read once, by the same reads that decided ``is_scale``: as text with
trailing NULs and spaces stripped when it is a fixed-length string of one element and at most 64
bytes, ``None`` otherwise. ``"IMAGE"`` marks the zoo's HDF5 images (and a space-padded
``"IMAGE   "``); ``"DIMENSION_SCALE"`` the scales, so ``is_scale`` is unchanged on every ci
fixture; a variable-length, 65-byte, non-string, null or two-element ``CLASS`` gives ``None``;
no HDF5 identifier is leaked.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5a, h5f, h5s, h5t

from tests import guard
from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, inspect_node
from tinyh5.core.util import MiB

OBJ_TYPES = h5f.OBJ_DATASET | h5f.OBJ_GROUP | h5f.OBJ_DATATYPE | h5f.OBJ_ATTR
CI_FIXTURES = (
    "bad",
    "big_table",
    "huge_contig",
    "huge_sparse",
    "pandas_store",
    "wide_group",
    "zoo",
)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


def _class_attr(
    obj: Any, value: bytes, *, pad: int = h5t.STR_NULLTERM, shape: Any = (), size: int = 0
) -> None:
    """A fixed-length ``CLASS`` attribute as the HDF5 Image and Dimension Scale specs (and
    PyTables) write it; ``size`` 0 is the value's length plus a terminator."""
    width = size or len(value) + 1
    tid = h5t.C_S1.copy()
    tid.set_size(width)
    tid.set_strpad(pad)
    space = h5s.create(h5s.SCALAR) if shape == () else h5s.create_simple(shape)
    aid = h5a.create(obj.id, b"CLASS", tid, space)
    aid.write(np.full(shape, value, dtype=f"S{width}"), mtype=tid)
    aid.close()


def _open_objects() -> tuple[int, int]:
    gc.collect()
    return (
        int(h5f.get_obj_count(h5f.OBJ_ALL, OBJ_TYPES)),
        int(h5f.get_obj_count(h5f.OBJ_ALL, h5f.OBJ_FILE)),
    )


@pytest.fixture
def classes(tmp_path: Path) -> Path:
    path = tmp_path / "classes.h5"
    with h5py.File(path, "w") as f:
        names = (
            "padded",
            "nullpad",
            "nulls",
            "exact64",
            "long65",
            "vlen",
            "number",
            "empty",
            "two",
            "one_element",
            "scale_padded",
            "undecodable",
            "none",
        )
        for name in names:
            f.create_dataset(name, data=np.zeros((70, 70), "u1"))
        _class_attr(f["padded"], b"IMAGE   ", pad=h5t.STR_SPACEPAD, size=8)
        _class_attr(f["nullpad"], b"TABLE", pad=h5t.STR_NULLPAD, size=16)
        _class_attr(f["nulls"], b"IMAGE\x00\x00 \x00", pad=h5t.STR_NULLPAD, size=9)
        _class_attr(f["exact64"], b"I" * 64, pad=h5t.STR_NULLPAD, size=64)
        _class_attr(f["long65"], b"IMAGE" + b" " * 60, pad=h5t.STR_SPACEPAD, size=65)
        f["vlen"].attrs["CLASS"] = "IMAGE"  # h5py writes str as a variable-length string
        f["number"].attrs["CLASS"] = np.int32(7)
        f["empty"].attrs["CLASS"] = h5py.Empty("S16")
        _class_attr(f["two"], b"IMAGE", shape=(2,))
        _class_attr(f["one_element"], b"IMAGE", shape=(1,))
        _class_attr(f["scale_padded"], b"DIMENSION_SCALE ", pad=h5t.STR_SPACEPAD, size=17)
        _class_attr(f["undecodable"], b"IM\xffAGE")
        scale = f.create_dataset("scale", data=np.arange(70.0))
        scale.make_scale("rows")
        f["none"].dims[0].attach_scale(scale)
    return path


EXPECTED = {
    "padded": "IMAGE",
    "nullpad": "TABLE",
    "nulls": "IMAGE",
    "exact64": "I" * 64,
    "long65": None,
    "vlen": None,
    "number": None,
    "empty": None,
    "two": None,
    "one_element": "IMAGE",
    "scale_padded": "DIMENSION_SCALE",
    "undecodable": "IM\udcffAGE",
    "none": None,
    "scale": "DIMENSION_SCALE",
}


def test_class_names_of_tmp_datasets(classes: Path, budget: MemoryBudget) -> None:
    before = sum(guard.read_counts().values())
    with LocalH5File(classes, budget) as handle:
        infos = {name: inspect_node(handle, f"/{name}") for name in EXPECTED}
    assert {name: info.class_name for name, info in infos.items()} == EXPECTED
    for name, info in infos.items():
        assert info.is_scale is (EXPECTED[name] == "DIMENSION_SCALE"), name
    assert sum(guard.read_counts().values()) == before  # attributes only, no dataset value
    # The scale attached to "none" is still found (dimension info read apart from CLASS).
    assert infos["none"].dim_scales[0][0].name == "rows"
    undecodable = infos["undecodable"].class_name
    assert undecodable is not None
    assert undecodable.encode("utf-8", "surrogateescape") == b"IM\xffAGE"


def test_class_names_leak_no_identifier(classes: Path, budget: MemoryBudget) -> None:
    unopened = _open_objects()
    with LocalH5File(classes, budget) as handle:
        for name in EXPECTED:
            inspect_node(handle, f"/{name}")
        before = _open_objects()
        for _ in range(30):
            for name in EXPECTED:
                inspect_node(handle, f"/{name}")
        assert _open_objects() == before
    assert _open_objects() == unopened  # no datatype outlived the file


def test_zoo_images_and_scales(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    with LocalH5File(zoo, budget) as handle:
        for path in ("/images/gray", "/images/large", "/images/rgb"):
            info = inspect_node(handle, path)
            assert info.class_name == "IMAGE", path
            assert not info.is_scale
        stack = inspect_node(handle, "/images/stack")
        assert stack.class_name is None
        for path in ("/netcdf/lat", "/netcdf/lon", "/netcdf/time", "/netcdf/nv"):
            info = inspect_node(handle, path)
            assert info.class_name == "DIMENSION_SCALE", path
            assert info.is_scale
        assert inspect_node(handle, "/netcdf/temperature").class_name is None


def _old_is_scale(dataset: h5py.Dataset) -> bool:
    """Milestone 2-4's rule: a fixed-length string ``CLASS`` of one element and at most 64
    bytes whose value, trailing NULs stripped, is ``DIMENSION_SCALE``."""
    if "CLASS" not in dataset.attrs:
        return False
    aid = h5a.open(dataset.id, b"CLASS")
    tid = aid.get_type()
    if (
        tid.get_class() != h5t.STRING
        or tid.is_variable_str()
        or tid.get_size() > 64
        or aid.shape is None
        or int(np.prod(aid.shape)) != 1
    ):
        return False
    value = np.zeros(aid.shape, dtype=f"S{tid.get_size()}")
    aid.read(value, mtype=tid)
    return bytes(value.reshape(-1)[0]).rstrip(b"\x00") == b"DIMENSION_SCALE"


def _datasets(path: str) -> Iterator[tuple[str, bool]]:
    try:
        with h5py.File(path, "r") as f:
            found: list[tuple[str, bool]] = []

            def visit(name: str, obj: object) -> None:
                if isinstance(obj, h5py.Dataset):
                    found.append(("/" + name, _old_is_scale(obj)))

            f.visititems(visit)
    except (OSError, RuntimeError, KeyError):
        return  # not HDF5, or damaged beyond a walk (the bad fixtures)
    yield from found


def test_is_scale_unchanged_on_every_ci_fixture(
    fixtures: FixtureStore, budget: MemoryBudget
) -> None:
    files = sorted(
        str(fixtures.root / filename)
        for name in CI_FIXTURES
        for filename in fixtures.entry(name)["files"]  # generated when needed
    )
    checked = scales = 0
    for path in files:
        entries = list(_datasets(path))
        if not entries:
            continue
        with open_file(path, budget) as handle:
            for dataset, was_scale in entries:
                info: NodeInfo = inspect_node(handle, dataset)
                assert info.is_scale is was_scale, (path, dataset)
                assert info.is_scale is (info.class_name == "DIMENSION_SCALE"), (path, dataset)
                checked += 1
                scales += was_scale
    assert checked >= 300
    assert scales == 5  # zoo.h5: /netcdf's time, lat, lon and nv, /netcdf_dsg's obs

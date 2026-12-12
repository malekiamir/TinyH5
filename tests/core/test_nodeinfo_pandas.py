"""``NodeInfo.pandas_type`` and the Milestone 5b NodeInfo fields (contract 4.1.5, 3.6.1).

``inspect_node`` reads ``pandas_type`` for groups and datasets by the ``CLASS`` rules: a scalar
fixed-length string of at most 64 bytes (trailing NULs and spaces stripped); a variable-length,
65-byte, non-string, null or two-element one gives ``None``; no identifier is leaked. Every
pandas key of ``pandas_store.h5`` carries its manifest type and nothing else does. The new
fields default so that every existing construction stays valid; ``SourceRef`` is plain and
picklable; ``TableRefusedError`` keeps its reason and path through pickling.
"""

from __future__ import annotations

import gc
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5a, h5f, h5s, h5t

from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TableRefusedError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, SourceRef, inspect_node
from tinyh5.core.util import MiB

OBJ_TYPES = h5f.OBJ_DATASET | h5f.OBJ_GROUP | h5f.OBJ_DATATYPE | h5f.OBJ_ATTR


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


def _attr(obj: Any, value: bytes, *, pad: int = h5t.STR_NULLTERM, shape: Any = (),
          size: int = 0) -> None:  # fmt: skip
    width = size or len(value) + 1
    tid = h5t.C_S1.copy()
    tid.set_size(width)
    tid.set_strpad(pad)
    space = h5s.create(h5s.SCALAR) if shape == () else h5s.create_simple(shape)
    aid = h5a.create(obj.id, b"pandas_type", tid, space)
    aid.write(np.full(shape, value, dtype=f"S{width}"), mtype=tid)
    aid.close()


@pytest.fixture
def matrix(tmp_path: Path) -> Path:
    path = tmp_path / "pandas_type.h5"
    with h5py.File(path, "w") as f:
        for kind in ("group", "dataset"):

            def make(name: str, kind: str = kind) -> Any:
                if kind == "group":
                    return f.create_group(f"{kind}/{name}")
                return f.create_dataset(f"{kind}/{name}", data=np.arange(3))

            _attr(make("frame"), b"frame")
            _attr(make("nullpad"), b"frame_table", pad=h5t.STR_NULLPAD, size=16)
            _attr(make("spacepad"), b"series   ", pad=h5t.STR_SPACEPAD)
            _attr(make("sixty_four"), b"x" * 64, size=64)
            _attr(make("sixty_five"), b"x" * 65, size=65)
            _attr(make("two"), b"frame", shape=(2,))
            make("vlen").attrs["pandas_type"] = "frame"  # h5py writes str as variable-length
            make("number").attrs["pandas_type"] = np.int64(7)
            make("null").attrs["pandas_type"] = h5py.Empty("S5")
            make("absent")
            make("other_attr").attrs["CLASS"] = np.bytes_(b"GROUP")
    return path


EXPECTED = {
    "frame": "frame",
    "nullpad": "frame_table",
    "spacepad": "series",
    "sixty_four": "x" * 64,
    "sixty_five": None,
    "two": None,
    "vlen": None,
    "number": None,
    "null": None,
    "absent": None,
    "other_attr": None,
}


@pytest.mark.parametrize("kind", ["group", "dataset"])
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_pandas_type_matrix(matrix: Path, budget: MemoryBudget, kind: str, name: str) -> None:
    handle = open_file(matrix, budget)
    try:
        gc.collect()
        before = h5f.get_obj_count(handle.h5().id, OBJ_TYPES)
        info = inspect_node(handle, f"/{kind}/{name}")
        assert info.pandas_type == EXPECTED[name]
        assert info.kind is (NodeKind.GROUP if kind == "group" else NodeKind.DATASET)
        gc.collect()
        assert h5f.get_obj_count(handle.h5().id, OBJ_TYPES) == before
    finally:
        handle.close()


def test_fixture_pandas_types(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    expected: dict[str, str] = fixtures.info("pandas_store")["pandas_groups"]
    path = fixtures.path("pandas_store", "pandas_store.h5")
    handle: LocalH5File = open_file(path, budget)
    try:
        objects: list[str] = []
        with h5py.File(path, "r") as f:
            f.visit(lambda name: objects.append("/" + name))
        assert len(objects) > len(expected)
        for obj in objects:
            info = inspect_node(handle, obj)
            assert info.pandas_type == expected.get(obj), obj
            assert info.table_kind is None
            assert info.table_notes == ()
            assert info.sources == ()
            assert info.index_source is None
    finally:
        handle.close()


def test_new_fields_default_and_records_are_plain() -> None:
    info = NodeInfo("/a", "a", NodeKind.GROUP)
    assert (info.pandas_type, info.table_kind, info.table_notes) == (None, None, ())
    assert (info.sources, info.index_source) == ((), None)
    ref = SourceRef("/g/table", ("values_block_1",), sub=1)
    assert (ref.axis, ref.index) == (0, (0,))
    assert pickle.loads(pickle.dumps(ref)) == ref  # noqa: S301 (own objects)
    with pytest.raises(AttributeError):
        ref.path = "/x"  # type: ignore[misc]
    rich = NodeInfo(
        "/g\x00table", "g", NodeKind.DATASET, sources=(ref,), index_source=ref,
        table_kind="pandas_frame_table", table_notes=("note",), pandas_type="frame_table",
    )  # fmt: skip
    assert pickle.loads(pickle.dumps(rich)) == rich  # noqa: S301 (own objects)


def test_table_refused_error() -> None:
    error = TableRefusedError("the group has 2,000 links; a pandas key has at most 1,024.",
                              path="/store/key")  # fmt: skip
    assert isinstance(error, TinyH5Error)
    assert error.user_message == error.reason == str(error)
    assert error.path == "/store/key"
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 (own objects)
    assert (type(copy), copy.reason, copy.path) == (TableRefusedError, error.reason, error.path)


@pytest.fixture
def opened(matrix: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(matrix, budget)
    try:
        yield handle
    finally:
        handle.close()


def test_badge_and_other_fields_unchanged(opened: LocalH5File) -> None:
    info = inspect_node(opened, "/group/frame")
    assert info.badge == "group"
    assert info.class_name is None
    data = inspect_node(opened, "/dataset/other_attr")
    assert data.class_name == "GROUP"
    assert data.pandas_type is None

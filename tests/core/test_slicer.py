"""slicer: every value TinyH5 shows is read here, so these tests compare what the Slicer returns
with the NumPy arrays the tests wrote (never with values read back through h5py), across
layouts, dimensionalities, selections, byte orders and datatypes; and they check the memory
rules: blocks, caching, fill-value shortcuts, budget leases, refusals before any data call, and
streaming without allocating the output. Files are small and built in ``tmp_path``.
"""

from __future__ import annotations

import errno
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import tracemalloc
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import psutil
import pytest
from h5py import h5d, h5p, h5s, h5t

from tests import guard
from tests.conftest import X87_NUMPY
from tinyh5.core import slicer as slicer_module
from tinyh5.core.blockcache import BlockCache
from tinyh5.core.budget import (
    BLOCK_CACHE,
    DECODED_STRINGS,
    PLOT_BUFFERS,
    READ_SCRATCH,
    MemoryBudget,
)
from tinyh5.core.cost import SOURCE_FILE_OVERHEAD, headroom
from tinyh5.core.errors import (
    BUDGET_HINT,
    BrokenLinkError,
    BudgetExceededError,
    ChunkTooLargeError,
    FieldNotFoundError,
    FileChangedError,
    FileGoneError,
    FileOpenError,
    LinkedFileError,
    NotADatasetError,
    ObjectNotFoundError,
    ReadTooExpensiveError,
    SelectionError,
    TinyH5Error,
    UnsupportedDtypeError,
)
from tinyh5.core.filehandle import DatasetPool, LocalH5File, open_file
from tinyh5.core.selection import BLOCK_TARGET_BYTES, MIN_BLOCK_BYTES, Block
from tinyh5.core.slicer import (
    DEFAULT_OBJECT_BYTES,
    VLEN_PROBE_ELEMENTS,
    ReadPlan,
    ReadRequest,
    Slicer,
)
from tinyh5.core.util import GiB, KiB, MiB, fmt_bytes, measure_object_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES: dict[int, tuple[int, ...]] = {
    1: (23,),
    2: (11, 9),
    3: (7, 6, 5),
    4: (5, 4, 3, 6),
    5: (3, 4, 5, 3, 4),
}
#: Odd chunk shapes that do not divide the dataset (partial edge chunks everywhere).
CHUNKS: dict[int, tuple[int, ...]] = {
    1: (5,),
    2: (4, 3),
    3: (3, 4, 2),
    4: (2, 3, 2, 5),
    5: (2, 3, 2, 2, 3),
}
LAYOUTS = ("contiguous", "chunked", "compact")
COMPOUND = np.dtype(
    [
        ("a", "<i4"),
        ("b", ">f8"),
        ("c", "S5"),
        ("d", h5py.string_dtype()),
        ("e", [("x", "<f4"), ("y", ">i2")]),
    ]
)
X87_VALUES = (1.5, -2.0, 1e10, 0.0)


# ------------------------------------------------------------------------------- helpers
def reads() -> int:
    """Guarded h5py read calls so far (allowed calls from the Slicer included)."""
    return sum(guard.read_counts().values())


def getitem_calls() -> int:
    counts = guard.read_counts()
    return sum(n for name, n in counts.items() if name.endswith("__getitem__"))


@contextmanager
def opened(path: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(path, budget)
    try:
        yield handle
    finally:
        handle.close()


def fetch(slicer: Slicer, handle: LocalH5File, request: ReadRequest) -> np.ndarray[Any, Any]:
    """Read and release; the array stays valid (it is owned by the caller)."""
    with slicer.read(handle, request) as result:
        return result.array


def low_level(
    parent: Any, name: str, tid: Any, data: np.ndarray[Any, Any], *, mtype: Any = None
) -> None:
    """A contiguous dataset of HDF5 type ``tid`` written from ``data`` (``mtype`` defaults to
    the file type: the bytes go to the file unconverted)."""
    space = h5s.create_simple(tuple(int(s) for s in data.shape))
    dsid = h5d.create(parent.id, name.encode(), tid, space)
    dsid.write(h5s.ALL, h5s.ALL, data, mtype=tid if mtype is None else mtype)
    dsid.close()


def compact(parent: Any, name: str, data: np.ndarray[Any, Any]) -> None:
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.COMPACT)
    space = h5s.create_simple(data.shape)
    dsid = h5d.create(parent.id, name.encode(), h5t.py_create(data.dtype), space, dcpl=dcpl)
    dsid.write(h5s.ALL, h5s.ALL, data)
    dsid.close()


def x87_type() -> Any:
    """x87 80-bit extended precision padded to 16 bytes (Linux x86_64 long double)."""
    tid = h5t.IEEE_F64LE.copy()
    tid.set_size(16)
    tid.set_precision(80)
    tid.set_fields(79, 64, 15, 0, 64)
    tid.set_ebias(16383)
    tid.set_norm(h5t.NORM_NONE)
    return tid


def x87_bytes(value: float) -> bytes:
    if value == 0.0:
        return bytes(16)
    mantissa, exponent = math.frexp(abs(value))
    bits = int(mantissa * 2.0**64) | ((exponent - 1 + 16383) << 64)
    if value < 0:
        bits |= 1 << 79
    return bits.to_bytes(16, "little")


def selections(shape: tuple[int, ...]) -> list[Any]:
    """Full, stepped, negative-int, mixed, per-axis-step and empty selections."""
    n = len(shape)
    return [
        None,
        tuple(slice(1, None, 2) for _ in shape),
        (-1, *tuple(slice(None, None, 3) for _ in shape[1:])),
        tuple(slice(-3, None) if d % 2 == 0 else 1 for d in range(n)),
        tuple(slice(0, s, 1 + d) for d, s in enumerate(shape)),
        (0,) * n,
        (slice(2, 2),),
        (slice(-100, 100, 4),),
    ]


def reference(data: np.ndarray[Any, Any], sel: Any) -> np.ndarray[Any, Any]:
    return np.asarray(data[...] if sel is None else data[sel])


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.cache.close()


# ------------------------------------------------------------------------- layouts × ndim
@pytest.fixture(scope="module")
def grid_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("grid") / "grid.h5"
    with h5py.File(path, "w") as f:
        for ndim, shape in SHAPES.items():
            data = (np.arange(math.prod(shape), dtype="<i4") * 3 - 7).reshape(shape)
            f.create_dataset(f"contiguous_{ndim}", data=data)
            f.create_dataset(f"chunked_{ndim}", data=data, chunks=CHUNKS[ndim], compression="gzip")
            compact(f, f"compact_{ndim}", data)
        f.create_dataset(
            "resizable", data=np.arange(70.0).reshape(10, 7), maxshape=(None, None), chunks=(16, 16)
        )
    return path


@pytest.mark.parametrize("ndim", sorted(SHAPES))
@pytest.mark.parametrize("layout", LAYOUTS)
def test_layouts_and_selections(grid_file: Path, layout: str, ndim: int) -> None:
    shape = SHAPES[ndim]
    data = (np.arange(math.prod(shape), dtype="<i4") * 3 - 7).reshape(shape)
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    with opened(grid_file, budget) as handle:
        for sel in selections(shape):
            expected = reference(data, sel)
            for axis in range(ndim):
                for target in (BLOCK_TARGET_BYTES, 16):
                    for use_cache in (True, False):
                        request = ReadRequest(
                            f"/{layout}_{ndim}",
                            sel,
                            block_axis=axis,
                            target_block_bytes=target,
                            use_cache=use_cache,
                        )
                        with slicer.read(handle, request) as result:
                            assert result.array.dtype == np.dtype("<i4")
                            np.testing.assert_array_equal(result.array, expected)
                            assert result.array.shape == expected.shape
                            assert result.array.flags.writeable
                            assert result.array.flags.owndata or result.array.base is None
        assert budget.used(READ_SCRATCH) == 0


def test_negative_block_axis_and_partial_edge_chunks(
    grid_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    data = np.arange(70.0).reshape(10, 7)
    with opened(grid_file, budget) as handle:
        for sel in (None, (slice(3, None), slice(None, None, 2)), (9, -1)):
            got = fetch(slicer, handle, ReadRequest("/resizable", sel, block_axis=-1))
            np.testing.assert_array_equal(got, reference(data, sel))
        with pytest.raises(SelectionError):
            slicer.read(handle, ReadRequest("/resizable", block_axis=2))


def test_chunk_parts_respect_the_target(grid_file: Path, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    with opened(grid_file, budget) as handle:
        plan = slicer.plan(handle, ReadRequest("/chunked_2", target_block_bytes=8))
        assert plan.blocks is not None
        assert plan.blocks.kind == "chunked"
        assert plan.blocks.rows_per_block == 1  # 3 columns × 4 bytes > 8: one row per part
        result = slicer.read(handle, ReadRequest("/chunked_2", target_block_bytes=8))
        assert result.plan_blocks == 11 * 3  # 11 rows × 3 column chunks
        result.release()


# ----------------------------------------------------------------------------- byte order
def _table() -> np.ndarray[Any, Any]:
    table = np.zeros(9, COMPOUND)
    table["a"] = np.arange(9)
    table["b"] = np.arange(9) * 0.5
    table["c"] = [f"c{i}".encode() for i in range(9)]
    table["d"] = [("ü" * i).encode() for i in range(9)]
    table["e"]["x"] = np.arange(9) / 4
    table["e"]["y"] = -np.arange(9)
    return table


def _typed_values(code: str) -> np.ndarray[Any, Any]:
    if code[1] == "u":
        return np.arange(40, dtype=code)
    return (np.arange(40) - 20).astype(code)


@pytest.fixture
def typed_file(tmp_path: Path) -> Path:
    path = tmp_path / "typed.h5"
    with h5py.File(path, "w") as f:
        for code in (">f8", ">i4", ">u2", ">i8", "<f4"):
            values = _typed_values(code)
            f.create_dataset(f"c_{code[1:]}", data=values)
            f.create_dataset(f"k_{code[1:]}", data=values.reshape(8, 5), chunks=(3, 2))
        table = _table()
        f.create_dataset("table", data=table, chunks=(4,))
        f.create_dataset("table_contig", data=table)
        f.create_dataset("plain", data=np.arange(10.0))
    return path


def test_big_endian_native_and_file_order(
    typed_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(typed_file, budget) as handle:
        for code in (">f8", ">i4", ">u2", ">i8", "<f4"):
            values = _typed_values(code)
            for name, expected in (
                (f"/c_{code[1:]}", values),
                (f"/k_{code[1:]}", values.reshape(8, 5)),
            ):
                for use_cache in (True, False):
                    native = fetch(slicer, handle, ReadRequest(name, use_cache=use_cache))
                    assert native.dtype == np.dtype(code).newbyteorder("=")
                    assert native.dtype.isnative
                    np.testing.assert_array_equal(native, expected)
                    kept = fetch(
                        slicer, handle, ReadRequest(name, native=False, use_cache=use_cache)
                    )
                    assert kept.dtype == np.dtype(code)
                    np.testing.assert_array_equal(kept, expected)


# ------------------------------------------------------------------------------- compounds
@pytest.mark.parametrize("path", ["/table", "/table_contig"])
def test_compound_field_subsets_in_requested_order(
    typed_file: Path, budget: MemoryBudget, slicer: Slicer, path: str
) -> None:
    table = _table()
    with opened(typed_file, budget) as handle:
        for fields in (("e", "a"), ("d",), ("b", "c"), ("c", "e", "b", "d", "a")):
            for sel in (None, slice(2, 8, 3), 4, slice(-1, None)):
                got = fetch(slicer, handle, ReadRequest(path, sel, fields=fields))
                assert got.dtype.names == fields
                expected = table[...] if sel is None else table[sel]
                for name in fields:
                    if name == "e":
                        np.testing.assert_array_equal(got["e"]["x"], expected["e"]["x"])
                        np.testing.assert_array_equal(got["e"]["y"], expected["e"]["y"])
                        assert got.dtype["e"]["y"].isnative
                    elif name == "d":
                        assert np.ravel(got["d"]).tolist() == np.ravel(expected["d"]).tolist()
                        assert all(isinstance(v, bytes) for v in np.ravel(got["d"]))
                    else:
                        np.testing.assert_array_equal(got[name], expected[name])
                if "b" in fields:
                    assert got.dtype["b"].isnative
        whole = fetch(slicer, handle, ReadRequest(path))
        assert whole.dtype.names == COMPOUND.names
        np.testing.assert_array_equal(whole["b"], table["b"])
        kept = fetch(slicer, handle, ReadRequest(path, fields=("b",), native=False))
        assert kept.dtype["b"] == np.dtype(">f8")
        np.testing.assert_array_equal(kept["b"], table["b"])
        single = fetch(slicer, handle, ReadRequest(path, 3, fields="a"))  # type: ignore[arg-type]
        assert single.shape == ()
        assert single.dtype.names == ("a",)
        assert int(single["a"]) == 3


def test_field_errors(typed_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(typed_file, budget) as handle:
        before = reads()
        with pytest.raises(FieldNotFoundError) as info:
            slicer.read(handle, ReadRequest("/table", fields=("a", "zz")))
        assert isinstance(info.value, KeyError)
        assert "zz" in str(info.value)
        with pytest.raises(FieldNotFoundError):
            slicer.plan(handle, ReadRequest("/plain", fields=("a",)))
        assert reads() == before
    with pytest.raises(SelectionError):
        ReadRequest("/table", fields=("a", "a"))
    with pytest.raises(SelectionError):
        ReadRequest("/table", fields=())
    with pytest.raises(TypeError):
        ReadRequest("/table", fields=(1,))  # type: ignore[arg-type]


# --------------------------------------------------------------------------------- dtypes
@pytest.fixture
def dtype_file(tmp_path: Path) -> Path:
    path = tmp_path / "dtypes.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "utf8",
            data=np.array(["", "plain", "héllo wörld", "日本語 🚀"], dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )
        f.create_dataset(
            "ascii",
            data=np.array([b"alpha", b"", b"tab\there"], dtype=object),
            dtype=h5py.string_dtype("ascii"),
        )
        f.create_dataset("scalar_str", data="scalar ✓", dtype=h5py.string_dtype())
        for order in ("<", ">"):
            base = np.dtype(f"{order}i4")
            vl = f.create_dataset(
                "vlen_be" if order == ">" else "vlen",
                shape=(5,),
                dtype=h5py.vlen_dtype(base),
                chunks=(2,),
            )
            for i in range(5):
                vl[i] = (np.arange(i, dtype=base) * 1000 - 70000).astype(base)
        cvl = np.dtype([("n", "<i4"), ("v", h5py.vlen_dtype(np.dtype(">i8"))), ("w", ">f8")])
        rows = np.empty(4, cvl)
        rows["n"] = np.arange(4)
        rows["w"] = np.arange(4) * 1.5
        for i in range(4):
            rows["v"][i] = (np.arange(i + 1, dtype=">i8") * 2**40).astype(">i8")
        f.create_dataset("compound_vlen_be", data=rows)
        f.create_dataset("bool", data=np.array([True, False, True]))
        f.create_dataset(
            "enum",
            data=np.array([0, 1, 2, 7], "i1"),
            dtype=h5py.enum_dtype({"R": 0, "G": 1, "B": 2}, basetype="i1"),
        )
        f.create_dataset(
            "enum_be",
            data=np.array([1, 300], ">i2"),
            dtype=h5py.enum_dtype({"A": 1, "B": 300}, basetype=">i2"),
        )
        f.create_dataset("c8", data=np.array([1 + 2j, -3.5 + 0.25j], np.complex64))
        f.create_dataset("c16_be", data=np.array([1 + 2j, 1e300 - 1e-300j], ">c16"), chunks=(1,))
        low_level(f, "native_c16", h5t.COMPLEX_IEEE_F64LE, np.array([1 + 2j, -1j], "<c16"))
        low_level(f, "native_c16_be", h5t.COMPLEX_IEEE_F64BE, np.array([1 + 2j, -1j], ">c16"))
        c32 = getattr(h5t, "COMPLEX_IEEE_F16LE", None)
        if c32 is not None:
            low_level(
                f,
                "complex32",
                c32,
                np.array([1 + 2j, 0.5 - 0.25j], np.complex64),
                mtype=h5t.NATIVE_FLOAT_COMPLEX,
            )
        f.create_dataset("f16", data=np.array([0.5, -2.0, 65504.0, np.inf], np.float16))
        f.create_dataset("opaque", data=np.frombuffer(bytes(range(48)), "V16"))
        tagged = h5t.create(h5t.OPAQUE, 16)
        tagged.set_tag(b"tinyh5:test")
        low_level(f, "opaque_tagged", tagged, np.frombuffer(bytes(range(100, 148)), "V16").copy())
        low_level(f, "bitfield8", h5t.STD_B8LE, np.array([1, 128, 255], "u1"))
        low_level(f, "bitfield16_be", h5t.STD_B16BE, np.array([1, 0x8000, 0x1234], ">u2"))
        refs = f.create_dataset("refs", shape=(3,), dtype=h5py.ref_dtype)
        refs[0] = f["bool"].ref
        refs[1] = f["c8"].ref
        regions = f.create_dataset("regions", shape=(1,), dtype=h5py.regionref_dtype)
        regions[0] = f["f16"].regionref[1:3]
        raw = np.frombuffer(b"".join(x87_bytes(v) for v in X87_VALUES), "V16").copy()
        low_level(f, "x87", x87_type(), raw)
        low_level(f, "time", h5t.UNIX_D64LE, np.array([0, 10, 1_700_000_000], "<i8"))
        ct = h5t.create(h5t.COMPOUND, 32)
        ct.insert(b"n", 0, h5t.STD_I64LE)
        ct.insert(b"x", 8, x87_type())
        ct.insert(b"t", 24, h5t.UNIX_D64LE)
        rec = np.zeros(4, [("n", "<i8"), ("x", "V16"), ("t", "<i8")])
        rec["n"] = np.arange(4)
        rec["x"] = raw
        rec["t"] = np.arange(4) * 60
        low_level(f, "x87_time_compound", ct, rec)
        array = f.create_dataset("array", shape=(2,), dtype=np.dtype((">i4", (4, 3))))
        array[...] = np.arange(24, dtype=">i4").reshape(2, 4, 3)
    return path


def test_vlen_strings_are_bytes(dtype_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(dtype_file, budget) as handle:
        utf8 = fetch(slicer, handle, ReadRequest("/utf8"))
        assert utf8.dtype.kind == "O"
        assert utf8.tolist() == [s.encode() for s in ["", "plain", "héllo wörld", "日本語 🚀"]]
        assert fetch(slicer, handle, ReadRequest("/ascii", slice(1, None))).tolist() == [
            b"",
            b"tab\there",
        ]
        scalar = fetch(slicer, handle, ReadRequest("/scalar_str"))
        assert scalar.shape == ()
        assert scalar[()] == "scalar ✓".encode()


@pytest.mark.parametrize("name", ["/vlen", "/vlen_be"])
def test_vlen_sequences_including_big_endian(
    dtype_file: Path, budget: MemoryBudget, slicer: Slicer, name: str
) -> None:
    code = ">i4" if name.endswith("_be") else "<i4"
    expected = [np.arange(i, dtype=code) * 1000 - 70000 for i in range(5)]
    with opened(dtype_file, budget) as handle:
        for sel in (None, slice(1, 5, 2), 4):
            got = fetch(slicer, handle, ReadRequest(name, sel))
            want = (
                expected
                if sel is None
                else expected[sel]
                if isinstance(sel, slice)
                else [expected[sel]]
            )
            flat = [got[()]] if got.ndim == 0 else list(got)
            assert len(flat) == len(want)
            for element, values in zip(flat, want, strict=True):
                assert element.dtype.isnative
                assert element.tolist() == values.tolist()
        kept = fetch(slicer, handle, ReadRequest(name, native=False))
        for element, values in zip(kept, expected, strict=True):
            assert element.tolist() == values.tolist()
            if element.size:
                assert element.dtype == np.dtype(code)
        # Element arrays are shared with cached blocks: they are read-only, so a caller cannot
        # change what the next read returns.
        again = fetch(slicer, handle, ReadRequest(name, 4))
        with pytest.raises(ValueError, match="read-only"):
            again[()][0] = 1
        assert fetch(slicer, handle, ReadRequest(name, 4))[()].tolist() == expected[4].tolist()


def test_big_endian_vlen_inside_a_compound(
    dtype_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(dtype_file, budget) as handle:
        for request in (
            ReadRequest("/compound_vlen_be"),
            ReadRequest("/compound_vlen_be", fields=("v", "n")),
        ):
            got = fetch(slicer, handle, request)
            for i in range(4):
                assert got["v"][i].tolist() == [k * 2**40 for k in range(i + 1)]
                assert int(got["n"][i]) == i
        kept = fetch(slicer, handle, ReadRequest("/compound_vlen_be", native=False))
        assert kept.dtype["w"] == np.dtype(">f8")
        assert kept["v"][3].tolist() == [k * 2**40 for k in range(4)]
        np.testing.assert_array_equal(kept["w"], np.arange(4) * 1.5)


def test_big_endian_vlen_of_compounds_keeps_its_values(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    # h5py swaps these itself: their elements come back right, labelled big-endian. Only vlen
    # sequences of plain numbers come back unswapped and labelled native (h5py 3.16).
    rec = np.dtype([("a", ">i4"), ("b", ">f8")])
    path = tmp_path / "vlen_cmp.h5"
    with h5py.File(path, "w") as f:
        dataset = f.create_dataset("cmpbe", shape=(2,), dtype=h5py.vlen_dtype(rec))
        dataset[0] = np.array([(1000, 0.25), (1001, 1.75)], dtype=rec)
        dataset[1] = np.array([(-7, -0.5)], dtype=rec)
        f.create_dataset("be", shape=(1,), dtype=h5py.vlen_dtype(np.dtype(">i4")))[0] = [1, 300]
    with opened(path, budget) as handle:
        for native in (True, False):
            for use_cache in (True, False, True):  # the last read comes from the cache
                request = ReadRequest("/cmpbe", native=native, use_cache=use_cache)
                out = fetch(slicer, handle, request)
                assert out[0].tolist() == [(1000, 0.25), (1001, 1.75)]
                assert out[1].tolist() == [(-7, -0.5)]
                assert out[0].dtype.isnative == native
                plain = fetch(slicer, handle, ReadRequest("/be", native=native))
                assert plain[0].tolist() == [1, 300]


def test_numeric_and_special_types(dtype_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(dtype_file, budget) as handle:
        boolean = fetch(slicer, handle, ReadRequest("/bool"))
        assert boolean.dtype == np.bool_
        assert boolean.tolist() == [True, False, True]
        enum = fetch(slicer, handle, ReadRequest("/enum"))
        assert enum.tolist() == [0, 1, 2, 7]
        assert h5py.check_enum_dtype(enum.dtype) == {"R": 0, "G": 1, "B": 2}
        enum_be = fetch(slicer, handle, ReadRequest("/enum_be"))
        assert enum_be.dtype.isnative
        assert enum_be.tolist() == [1, 300]
        assert fetch(slicer, handle, ReadRequest("/c8")).tolist() == [1 + 2j, -3.5 + 0.25j]
        c16 = fetch(slicer, handle, ReadRequest("/c16_be"))
        assert c16.dtype == np.complex128
        assert c16.tolist() == [1 + 2j, 1e300 - 1e-300j]
        for name in ("/native_c16", "/native_c16_be"):
            native = fetch(slicer, handle, ReadRequest(name))
            assert native.dtype == np.complex128
            assert native.tolist() == [1 + 2j, -1j]
        kept = fetch(slicer, handle, ReadRequest("/native_c16_be", native=False))
        assert kept.dtype == np.dtype(">c16")
        assert kept.tolist() == [1 + 2j, -1j]
        if "complex32" in handle.h5():
            with slicer.read(handle, ReadRequest("/complex32")) as result:
                assert result.array.dtype == np.complex64
                assert result.array.tolist() == [1 + 2j, 0.5 - 0.25j]
                assert result.warnings == ("complex32 shown as complex64",)
        f16 = fetch(slicer, handle, ReadRequest("/f16"))
        assert f16.dtype == np.float16
        assert f16.tolist() == [0.5, -2.0, 65504.0, math.inf]
        opaque = fetch(slicer, handle, ReadRequest("/opaque"))
        assert opaque.dtype == np.dtype("V16")
        assert opaque.tobytes() == bytes(range(48))
        tagged = fetch(slicer, handle, ReadRequest("/opaque_tagged", slice(1, None)))
        assert tagged.dtype == np.dtype("V16")
        assert tagged.tobytes() == bytes(range(116, 148))
        assert fetch(slicer, handle, ReadRequest("/bitfield8")).tolist() == [1, 128, 255]
        bits = fetch(slicer, handle, ReadRequest("/bitfield16_be"))
        assert bits.dtype == np.dtype("=u2")
        assert bits.tolist() == [1, 0x8000, 0x1234]
        bits_kept = fetch(slicer, handle, ReadRequest("/bitfield16_be", native=False))
        assert bits_kept.dtype == np.dtype(">u2")
        assert bits_kept.tolist() == [1, 0x8000, 0x1234]
        array = fetch(slicer, handle, ReadRequest("/array", slice(1, 2)))
        assert array.shape == (1, 4, 3)
        assert array.dtype == np.dtype("=i4")
        np.testing.assert_array_equal(array[0], np.arange(12, 24).reshape(4, 3))
        assert fetch(slicer, handle, ReadRequest("/array", native=False)).dtype == np.dtype(">i4")


def test_references(dtype_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(dtype_file, budget) as handle:
        refs = fetch(slicer, handle, ReadRequest("/refs"))
        f = handle.h5()
        assert f[refs[0]].name == "/bool"
        assert f[refs[1]].name == "/c8"
        assert not refs[2]  # never assigned: a null reference
        regions = fetch(slicer, handle, ReadRequest("/regions"))
        assert f[regions[0]].name == "/f16"


def test_long_double_and_time_raw(dtype_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(dtype_file, budget) as handle:
        with slicer.read(handle, ReadRequest("/x87")) as result:
            if X87_NUMPY is None:  # NumPy has no 80-bit float here: HDF5 converts to float64
                assert result.array.dtype == np.float64
                assert result.warnings == ("80-bit long double shown as float64",)
            else:  # Linux x86_64: h5py maps it to np.longdouble, read as it is, with no note
                assert result.array.dtype == X87_NUMPY
                assert result.warnings == ()
            assert result.array.tolist() == list(X87_VALUES)
        with slicer.read(handle, ReadRequest("/time")) as result:
            assert result.array.dtype == np.dtype("V8")
            assert result.array.view("<i8").tolist() == [0, 10, 1_700_000_000]
            assert result.warnings == ("time values shown as raw bytes",)
        mixed = fetch(slicer, handle, ReadRequest("/x87_time_compound", slice(1, None)))
        assert mixed["x"].tolist() == list(X87_VALUES[1:])
        assert mixed["t"].view("<i8").tolist() == [60, 120, 180]
        subset = fetch(slicer, handle, ReadRequest("/x87_time_compound", fields=("t", "n")))
        assert subset.dtype.names == ("t", "n")
        assert subset["n"].tolist() == [0, 1, 2, 3]


def test_unsupported_vlen_of_long_double(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    path = tmp_path / "vlen_x87.h5"
    with h5py.File(path, "w") as f:
        dsid = h5d.create(f.id, b"v", h5t.vlen_create(x87_type()), h5s.create_simple((2,)))
        dsid.close()
    with opened(path, budget) as handle:
        before = reads()
        if X87_NUMPY is None:  # h5py cannot read sequences of a type it cannot map
            with pytest.raises(UnsupportedDtypeError):
                slicer.read(handle, ReadRequest("/v"))
            assert reads() == before
        else:  # Linux x86_64: h5py maps the elements to np.longdouble; never written: empty
            with slicer.read(handle, ReadRequest("/v")) as result:
                assert result.array.shape == (2,)
                assert [len(seq) for seq in result.array] == [0, 0]


# ----------------------------------------------------------------------- shapes and empties
@pytest.fixture
def shapes_file(tmp_path: Path) -> Path:
    path = tmp_path / "shapes.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("scalar", data=2.5)
        scalar = np.zeros((), [("id", "<i4"), ("v", ">f8")])
        scalar["id"] = 7
        scalar["v"] = 1.25
        f.create_dataset("scalar_compound", data=scalar)
        f.create_dataset("null", data=h5py.Empty("f4"))
        f.create_dataset("zero", shape=(0, 5), maxshape=(None, 5), dtype="i4")
        f.create_dataset("data", data=np.arange(30.0).reshape(6, 5), chunks=(2, 2))
        f.create_group("group")
        f["soft_group"] = h5py.SoftLink("/group")
        f["broken"] = h5py.SoftLink("/nowhere")
        f.create_dataset("a\\b", data=np.arange(3))
    return path


def test_scalars(shapes_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(shapes_file, budget) as handle:
        for sel in (None, ()):
            with slicer.read(handle, ReadRequest("/scalar", sel)) as result:
                assert result.array.shape == ()
                assert float(result.array) == 2.5
                assert result.plan_blocks == 1
        compound = fetch(slicer, handle, ReadRequest("/scalar_compound", fields=("v",)))
        assert compound.shape == ()
        assert float(compound["v"]) == 1.25
        assert compound.dtype["v"].isnative
        with pytest.raises(SelectionError):
            slicer.read(handle, ReadRequest("/scalar", 0))


def test_null_zero_size_and_empty_selections_read_nothing(
    shapes_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(shapes_file, budget) as handle:
        before = reads()
        for path, sel, shape in (
            ("/null", None, (0,)),
            ("/null", (), (0,)),
            ("/zero", None, (0, 5)),
            ("/zero", (slice(None), 2), (0,)),
            ("/data", (slice(4, 2), slice(None)), (0, 5)),
            ("/data", (slice(None), slice(5, None)), (6, 0)),
        ):
            with slicer.read(handle, ReadRequest(path, sel)) as result:
                assert result.array.shape == shape
                assert result.plan_blocks == 0
                assert result.cost.peak == 0
            plan = slicer.plan(handle, ReadRequest(path, sel))
            assert plan.blocks is None
        assert reads() == before
        assert handle.pool.open_count == 0  # not even the pooled dataset was opened
        assert fetch(slicer, handle, ReadRequest("/null")).dtype == np.float32
        with pytest.raises(SelectionError, match="null"):
            slicer.read(handle, ReadRequest("/null", 0))
        assert list(slicer.iter_blocks(handle, ReadRequest("/zero"))) == []
        assert budget.used(READ_SCRATCH) == 0


def test_not_a_dataset_broken_and_missing(
    shapes_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(shapes_file, budget) as handle:
        before = reads()
        for path in ("/group", "/soft_group", "/"):
            with pytest.raises(NotADatasetError):
                slicer.read(handle, ReadRequest(path))
        with pytest.raises(BrokenLinkError):
            slicer.read(handle, ReadRequest("/broken"))
        with pytest.raises(ObjectNotFoundError):
            slicer.plan(handle, ReadRequest("/missing"))
        assert reads() == before


def test_paths_are_normalised_and_backslashes_are_names(
    shapes_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(shapes_file, budget) as handle:
        np.testing.assert_array_equal(
            fetch(slicer, handle, ReadRequest("data//")), np.arange(30.0).reshape(6, 5)
        )
        assert fetch(slicer, handle, ReadRequest("a\\b")).tolist() == [0, 1, 2]
        assert slicer.info(handle, "data") is slicer.info(handle, "/data")
    assert Slicer(budget).snippet(ReadRequest("a\\b")) == 'f["/a\\\\b"][:]'


# ------------------------------------------------------------------- VDS, external, links
def test_virtual_dataset_good_and_missing_source(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    for i in range(2):
        with h5py.File(tmp_path / f"src{i}.h5", "w") as f:
            f.create_dataset("d", data=(np.arange(40, dtype="f4") + 100 * i).reshape(10, 4))
    with h5py.File(tmp_path / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(20, 4), dtype="f4")
        for i in range(2):
            layout[10 * i : 10 * i + 10] = h5py.VirtualSource(f"src{i}.h5", "d", shape=(10, 4))
        f.create_virtual_dataset("v", layout, fillvalue=-9999.0)
    expected = np.concatenate([np.arange(40, dtype="f4"), np.arange(40, dtype="f4") + 100]).reshape(
        20, 4
    )
    request = ReadRequest("/v", (slice(5, 15), slice(None, None, 2)))
    with opened(tmp_path / "vds.h5", budget) as handle, slicer.read(handle, request) as result:
        np.testing.assert_array_equal(result.array, expected[5:15, ::2])
        assert result.warnings == ()
    os.remove(tmp_path / "src1.h5")
    with (
        opened(tmp_path / "vds.h5", budget) as handle,
        slicer.read(handle, ReadRequest("/v")) as result,
    ):
        np.testing.assert_array_equal(result.array[:10], expected[:10])
        assert (result.array[10:] == -9999.0).all()
        assert result.warnings == (
            (
                "1 source file of this virtual dataset is missing or cannot be read; its part "
                "shows the fill value."
            ),
        )
        assert result.cost.approximate


def source_series(folder: Path, n: int, rows: int = 1) -> Path:
    """``folder/vds.h5:/v``, float32 ``(rows * n, 4)``: rows ``rows*i .. rows*i+rows-1`` hold
    ``i`` and come from their own file ``s{i:04d}.h5`` (fill value -1)."""
    for i in range(n):
        with h5py.File(folder / f"s{i:04d}.h5", "w") as f:
            f.create_dataset("d", data=np.full((rows, 4), i, dtype="f4"))
    with h5py.File(folder / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(rows * n, 4), dtype="f4")
        for i in range(n):
            layout[rows * i : rows * (i + 1)] = h5py.VirtualSource(
                f"s{i:04d}.h5", "d", shape=(rows, 4)
            )
        f.create_virtual_dataset("v", layout, fillvalue=-1.0)
    return folder / "vds.h5"


@pytest.mark.skipif(sys.platform == "win32", reason="counts POSIX file descriptors")
def test_virtual_row_read_opens_only_its_source(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    """HDF5 opens every source a read touches and keeps it open while the virtual dataset is:
    one row must read one row (not a whole slab of 300 sources) and leave nothing open."""
    path = source_series(tmp_path, 300)
    process = psutil.Process()
    with opened(path, budget) as handle:
        before = process.num_fds()
        request = ReadRequest("/v", 250)
        blocks = slicer.plan(handle, request).blocks
        assert blocks is not None
        assert [(b.start, b.stop) for b in blocks] == [((250, 0), (251, 4))]
        assert fetch(slicer, handle, request).tolist() == [250.0] * 4
        assert process.num_fds() <= before + 1
        column = fetch(slicer, handle, ReadRequest("/v", (slice(None), 0)))
        np.testing.assert_array_equal(column, np.arange(300, dtype="f4"))
        assert process.num_fds() <= before + 1  # the sources were closed after the read


VDS_LIMIT_SCRIPT = r"""
import json, resource, sys
import numpy as np
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))  # a hard limit cannot be raised again
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import open_file
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB

n = int(sys.argv[2])
column = np.repeat(np.arange(n, dtype="f4"), 16)
budget = MemoryBudget(256 * MiB)
slicer = Slicer(budget)
report = {}
with open_file(sys.argv[1], budget) as handle:
    for name, request, expected in (
        ("cached", ReadRequest("/v", (slice(None), 0)), column),
        ("direct", ReadRequest("/v", (slice(None), 0), use_cache=False), column),
        ("stepped", ReadRequest("/v", (slice(5, None, 7), 0)), column[5::7]),
        ("row", ReadRequest("/v", (16 * 250 + 3, 1)), column[16 * 250 + 3]),
    ):
        with slicer.read(handle, request) as result:
            wrong = int(np.count_nonzero(result.array != expected))
            report[name] = [wrong, list(result.warnings)]
    report["streamed"] = sum(
        int(np.count_nonzero(values != column[dest]))
        for dest, values in slicer.iter_blocks(handle, ReadRequest("/v", (slice(None), 0)))
    )
print(json.dumps(report))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="sets RLIMIT_NOFILE")
def test_virtual_sources_beyond_the_open_file_limit(tmp_path: Path) -> None:
    """300 sources under a 128-descriptor limit (macOS apps started from Finder get 256): HDF5
    reads a source it cannot open as the fill value without any error, so reads must never
    hold more sources open than the limit allows."""
    path = source_series(tmp_path, 300, rows=16)
    proc = subprocess.run(
        [sys.executable, "-c", VDS_LIMIT_SCRIPT, str(path), "300"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    report = json.loads(proc.stdout)
    assert report == {
        "cached": [0, []],
        "direct": [0, []],
        "stepped": [0, []],
        "row": [0, []],
        "streamed": 0,
    }


def test_virtual_source_chunks_are_priced(tmp_path: Path, budget: MemoryBudget) -> None:
    """HDF5 decodes whole source chunks for any read of a virtual dataset (the sources inherit
    its 0-byte chunk cache): a source chunk larger than the budget is refused like a chunk of
    the dataset itself, before any value is read."""
    with h5py.File(tmp_path / "src.h5", "w") as f:
        f.create_dataset(
            "data", data=np.ones((1024, 1024)), chunks=(1024, 1024), compression="gzip"
        )  # one 8 MiB chunk
    with h5py.File(tmp_path / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(1024, 1024), dtype="<f8")
        layout[...] = h5py.VirtualSource("src.h5", "data", shape=(1024, 1024))
        f.create_virtual_dataset("v", layout, fillvalue=0.0)
    guard.reset_read_counts()
    small = Slicer(MemoryBudget(4 * MiB))
    with opened(tmp_path / "vds.h5", budget) as handle:
        for use_cache in (True, False):
            request = ReadRequest("/v", (0, slice(0, 4)), use_cache=use_cache)
            for call in (small.plan, small.read):
                with pytest.raises(ChunkTooLargeError) as info:
                    call(handle, request)
                assert str(info.value) == (
                    "Chunk too large for memory budget (8.0 MB chunk, 4.0 MB budget)"
                )
        assert reads() == 0
        roomy = Slicer(MemoryBudget(64 * MiB))
        for use_cache in (True, False):
            request = ReadRequest("/v", (0, slice(0, 4)), use_cache=use_cache)
            assert roomy.plan(handle, request).cost.decompress_bytes >= 16 * MiB
            assert fetch(roomy, handle, request).tolist() == [1.0] * 4


@pytest.mark.skipif(sys.platform == "win32", reason="counts POSIX file descriptors")
def test_virtual_reads_hold_at_most_the_cap_of_sources(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a cap of 3 open sources, every way of reading 40 sources splits blocks, closes and
    reopens the virtual dataset, and never keeps it in the pool."""
    monkeypatch.setattr(slicer_module, "MAX_OPEN_SOURCES", 3)
    path = source_series(tmp_path, 40, rows=4)
    column = np.repeat(np.arange(40, dtype="f4"), 4)
    process = psutil.Process()
    with opened(path, budget) as handle:
        slicer = Slicer(budget)
        before = process.num_fds()
        plan = slicer.plan(handle, ReadRequest("/v"))
        assert plan.cost.source_bytes == 3 * SOURCE_FILE_OVERHEAD
        most = 0
        real_ready = slicer_module._VirtualSession.ready

        def counting_ready(session: Any, block: Block) -> Any:
            nonlocal most
            most = max(most, process.num_fds() - before)  # what the blocks so far opened
            dataset = real_ready(session, block)
            assert len(session.opened) <= 3
            return dataset

        monkeypatch.setattr(slicer_module._VirtualSession, "ready", counting_ready)
        for use_cache in (True, False):
            request = ReadRequest("/v", (slice(None), 1), use_cache=use_cache)
            np.testing.assert_array_equal(fetch(slicer, handle, request), column)
            stepped = ReadRequest("/v", (slice(3, None, 5), 2), use_cache=use_cache)
            np.testing.assert_array_equal(fetch(slicer, handle, stepped), column[3::5])
        streamed = np.full(160, -5.0, dtype="f4")
        for dest, values in slicer.iter_blocks(handle, ReadRequest("/v", (slice(None), 0))):
            streamed[dest] = values
        np.testing.assert_array_equal(streamed, column)
        assert 0 < most <= 3 + 1  # the sources plus a descriptor for the listing itself
        assert process.num_fds() <= before + 1
        assert "/v" not in handle.pool  # never pooled: a pooled VDS keeps its sources open
        stream = slicer.iter_blocks(handle, ReadRequest("/v", (slice(None), 0)))
        next(stream)
        stream.close()  # closing early closes the virtual dataset and its sources too
        assert process.num_fds() <= before + 1


def test_virtual_printf_sources(tmp_path: Path, budget: MemoryBudget) -> None:
    """A ``%b`` mapping names a series of files, one per block of rows; pieces and pricing
    expand it block by block."""
    for k in range(5):
        with h5py.File(tmp_path / f"blk_{k}.h5", "w") as f:
            f.create_dataset(
                "d", data=np.full((10, 4), k, dtype="f4"), chunks=(5, 4), compression="gzip"
            )
    with h5py.File(tmp_path / "pvds.h5", "w") as f:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1.0, dtype="f4"))
        vspace = h5s.create_simple((50, 4), (h5s.UNLIMITED, 4))
        vspace.select_hyperslab((0, 0), (h5s.UNLIMITED, 1), stride=(10, 1), block=(10, 4))
        sspace = h5s.create_simple((10, 4), (h5s.UNLIMITED, 4))
        sspace.select_hyperslab((0, 0), (1, 1), block=(10, 4))
        dcpl.set_virtual(vspace, b"blk_%b.h5", b"d", sspace)
        space = h5s.create_simple((50, 4), (h5s.UNLIMITED, 4))
        h5d.create(f.id, b"p", h5t.IEEE_F32LE, space, dcpl=dcpl).close()
    expected = np.repeat(np.arange(5, dtype="f4"), 10)
    with opened(tmp_path / "pvds.h5", budget) as handle:
        slicer = Slicer(budget)
        np.testing.assert_array_equal(
            fetch(slicer, handle, ReadRequest("/p", (slice(None), 3))), expected
        )
        plan = slicer.plan(handle, ReadRequest("/p", (slice(12, 33), 0)))  # sources 1, 2 and 3
        assert plan.cost.source_bytes == 3 * SOURCE_FILE_OVERHEAD
        assert plan.cost.decompress_bytes >= 2 * 5 * 4 * 4  # a gzip chunk of 5 x 4 float32
        assert fetch(slicer, handle, ReadRequest("/p", (slice(12, 33), 0))).tolist() == (
            [1.0] * 8 + [2.0] * 10 + [3.0] * 3
        )


def test_virtual_vlen_strings_are_probed_through_the_sources(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slicer_module, "MAX_OPEN_SOURCES", 2)
    text = h5py.string_dtype()
    words = [[b"a" * (i + 1), b"b" * (2 * i + 1)] for i in range(6)]
    for i, pair in enumerate(words):
        with h5py.File(tmp_path / f"t{i}.h5", "w") as f:
            f.create_dataset("s", data=np.array(pair, dtype=object), dtype=text)
    with h5py.File(tmp_path / "tv.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(12,), dtype=text)
        for i in range(6):
            layout[2 * i : 2 * i + 2] = h5py.VirtualSource(f"t{i}.h5", "s", shape=(2,), dtype=text)
        f.create_virtual_dataset("v", layout)
    with opened(tmp_path / "tv.h5", budget) as handle:
        slicer = Slicer(budget)
        got = fetch(slicer, handle, ReadRequest("/v"))
        assert got.tolist() == [word for pair in words for word in pair]
        estimate = slicer.vlen_estimate(handle, "/v")
        assert estimate is not None
        assert estimate > 0


def test_unreadable_virtual_source_warns(tmp_path: Path, budget: MemoryBudget) -> None:
    """A source file without the source dataset reads as the fill value (HDF5 says nothing):
    the read warns, as it does for a missing source file. A source file that is not HDF5 fails
    the read instead, so it gets no such warning."""
    path = source_series(tmp_path, 3, rows=2)
    with h5py.File(tmp_path / "s0001.h5", "w") as f:
        f.create_dataset("other", data=np.zeros((2, 4), dtype="f4"))
    with opened(path, budget) as handle:
        slicer = Slicer(budget)
        with slicer.read(handle, ReadRequest("/v", (slice(None), 0))) as result:
            assert result.array.tolist() == [0.0, 0.0, -1.0, -1.0, 2.0, 2.0]
            assert result.warnings == (
                (
                    "1 source dataset of this virtual dataset could not be opened; its part "
                    "shows the fill value."
                ),
            )
        with slicer.read(handle, ReadRequest("/v", (slice(4, None), 0))) as result:
            assert result.warnings == ()  # only sources the read touches are inspected
    (tmp_path / "s0001.h5").write_bytes(b"not an HDF5 file" * 64)
    with opened(path, budget) as handle:
        slicer = Slicer(budget)
        assert slicer.plan(handle, ReadRequest("/v")).warnings == ()
        with pytest.raises(TinyH5Error):
            slicer.read(handle, ReadRequest("/v"))
        assert budget.used(READ_SCRATCH) == 0


def test_virtual_source_that_is_not_hdf5_or_too_small_names_its_file(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    """A source file that is not HDF5, or a source dataset smaller than its mapping, fails the
    read (measured: "file signature not found", "insufficient elements in destination
    selection"): the error names the source file, not the open file, and other sources read."""
    path = source_series(tmp_path, 3, rows=2)
    (tmp_path / "s0001.h5").write_bytes(b"not an HDF5 file" * 64)
    with h5py.File(tmp_path / "s0002.h5", "w") as f:
        f.create_dataset("d", data=np.full((1, 4), 2, dtype="f4"))  # the mapping wants 2 rows
    with opened(path, budget) as handle:
        assert slicer.plan(handle, ReadRequest("/v")).warnings == ()  # nothing reads as fill
        with pytest.raises(LinkedFileError) as foreign:
            slicer.read(handle, ReadRequest("/v", (slice(0, 4), 0)))
        assert foreign.value.reason == "is not an HDF5 file"
        assert foreign.value.files == (str(tmp_path / "s0001.h5"),)
        assert str(foreign.value) == (
            "A file that '/v' reads from is not an HDF5 file. File involved: s0001.h5."
        )
        assert "file signature not found" in foreign.value.detail
        with pytest.raises(LinkedFileError) as small:
            slicer.read(handle, ReadRequest("/v", (slice(4, 6), 0)))
        assert small.value.reason == "does not hold the data its mapping expects"
        assert small.value.files == (str(tmp_path / "s0002.h5"),)
        assert fetch(slicer, handle, ReadRequest("/v", (slice(0, 2), 0))).tolist() == [0.0, 0.0]
        assert budget.used(READ_SCRATCH) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="chmod cannot make a file unreadable")
def test_virtual_source_that_cannot_be_read_warns_once(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    """A source file this process may not read reads as the fill value: NodeInfo counts it with
    the missing sources, and the read says so once."""
    if os.geteuid() == 0:
        pytest.skip("root reads any file")
    path = source_series(tmp_path, 3, rows=2)
    locked = tmp_path / "s0001.h5"
    locked.chmod(0)
    try:
        with opened(path, budget) as handle, slicer.read(handle, ReadRequest("/v")) as result:
            assert result.array[:, 0].tolist() == [0.0, 0.0, -1.0, -1.0, 2.0, 2.0]
            assert result.warnings == (
                (
                    "1 source file of this virtual dataset is missing or cannot be read; its part "
                    "shows the fill value."
                ),
            )
    finally:
        locked.chmod(0o644)


def test_virtual_source_found_only_in_the_working_directory_warns(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5's last resort reads a same-named file of the working directory for a source that is
    not next to the virtual dataset: its values come from an unrelated file, not the fill."""
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    run1.mkdir()
    run2.mkdir()
    path = source_series(run1, 2, rows=2)
    os.remove(run1 / "s0001.h5")
    with h5py.File(run2 / "s0001.h5", "w") as f:
        f.create_dataset("d", data=np.full((2, 4), 7, dtype="f4"))
    monkeypatch.chdir(run2)
    with (
        opened(path, budget) as handle,
        slicer.read(handle, ReadRequest("/v", (slice(None), 0))) as r,
    ):
        assert r.array.tolist() == [0.0, 0.0, 7.0, 7.0]  # what HDF5 does: values of run2's file
        assert r.warnings == (
            (
                "1 source file of this virtual dataset is not next to it; HDF5 reads a file of the "
                "same name from the working directory instead, so its part shows values from "
                "another file."
            ),
        )


def test_virtual_pattern_sources_are_unchecked_and_say_so(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    """A ``%b`` mapping names a series of files TinyH5 does not look for one by one: the read
    says that a missing one would show the fill value."""
    for k in range(2):
        with h5py.File(tmp_path / f"blk_{k}.h5", "w") as f:
            f.create_dataset("d", data=np.full((3, 2), k, dtype="f4"))
    with h5py.File(tmp_path / "p.h5", "w") as f:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1, "f4"))
        vspace = h5s.create_simple((6, 2), (h5s.UNLIMITED, 2))
        vspace.select_hyperslab((0, 0), (h5s.UNLIMITED, 1), stride=(3, 1), block=(3, 2))
        sspace = h5s.create_simple((3, 2), (h5s.UNLIMITED, 2))
        sspace.select_hyperslab((0, 0), (1, 1), block=(3, 2))
        dcpl.set_virtual(vspace, b"blk_%b.h5", b"d", sspace)
        space = h5s.create_simple((6, 2), (h5s.UNLIMITED, 2))
        h5d.create(f.id, b"p", h5t.IEEE_F32LE, space, dcpl=dcpl).close()
    with opened(tmp_path / "p.h5", budget) as handle, slicer.read(handle, ReadRequest("/p")) as r:
        assert r.array[:, 0].tolist() == [0.0] * 3 + [1.0] * 3
        assert r.warnings == (
            (
                "1 mapping of this virtual dataset name source files TinyH5 did not check (%b "
                "series, or more files than it checks); a missing one shows the fill value."
            ),
        )


def test_virtual_dataset_behind_an_external_link(tmp_path: Path, budget: MemoryBudget) -> None:
    """Relative source names resolve next to the file holding the virtual dataset, also when it
    is reached through an external link from another folder."""
    sub = tmp_path / "sub"
    sub.mkdir()
    with h5py.File(sub / "src.h5", "w") as f:
        f.create_dataset("d", data=np.ones((1024, 1024)), chunks=(1024, 1024), compression="gzip")
    with h5py.File(sub / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(1024, 1024), dtype="<f8")
        layout[...] = h5py.VirtualSource("src.h5", "d", shape=(1024, 1024))
        f.create_virtual_dataset("v", layout, fillvalue=0.0)
    with h5py.File(tmp_path / "main.h5", "w") as f:
        f["link"] = h5py.ExternalLink("sub/vds.h5", "/v")
    with opened(tmp_path / "main.h5", budget) as handle:
        assert (
            fetch(Slicer(budget), handle, ReadRequest("/link", (0, slice(0, 3)))).tolist()
            == [1.0] * 3
        )
        with pytest.raises(ChunkTooLargeError) as info:  # the 8 MiB source chunk was found
            Slicer(MemoryBudget(4 * MiB)).plan(handle, ReadRequest("/link", (0, 0)))
        assert info.value.chunk_bytes == 8 * MiB


def test_virtual_sources_in_the_same_file_need_no_descriptors(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slicer_module, "MAX_OPEN_SOURCES", 1)
    with h5py.File(tmp_path / "self.h5", "w") as f:
        for i in range(4):
            f.create_dataset(f"d{i}", data=np.full((3,), i, dtype="i4"))
        layout = h5py.VirtualLayout(shape=(12,), dtype="i4")
        for i in range(4):
            layout[3 * i : 3 * i + 3] = h5py.VirtualSource(".", f"d{i}", shape=(3,))
        f.create_virtual_dataset("v", layout, fillvalue=-1)
    with opened(tmp_path / "self.h5", budget) as handle:
        slicer = Slicer(budget)
        plan = slicer.plan(handle, ReadRequest("/v"))
        assert plan.cost.source_bytes == 0
        assert plan.blocks is not None
        assert plan.blocks.n_blocks == 1
        assert fetch(slicer, handle, ReadRequest("/v")).tolist() == [i // 3 for i in range(12)]


def test_external_raw_storage(tmp_path: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    values = np.arange(60, dtype="<i4").reshape(6, 10)
    (tmp_path / "raw.bin").write_bytes(b"\0" * 16 + values.tobytes())
    with h5py.File(tmp_path / "ext.h5", "w") as f:
        f.create_dataset(
            "ext", shape=(6, 10), dtype="<i4", external=[("raw.bin", 16, values.nbytes)]
        )
        f.create_dataset("gone", shape=(4,), dtype="<f8", external=[("missing.raw", 0, 32)])
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)  # relative raw-file names must resolve next to the HDF5 file
    try:
        with opened(tmp_path / "ext.h5", budget) as handle:
            got = fetch(slicer, handle, ReadRequest("/ext", (slice(1, None, 2), slice(3, 8))))
            np.testing.assert_array_equal(got, values[1::2, 3:8])
            handle.h5()  # closes the pooled external dataset; the next read reopens it
            np.testing.assert_array_equal(fetch(slicer, handle, ReadRequest("/ext")), values)
            plan = slicer.plan(handle, ReadRequest("/gone"))
            assert plan.mem_dtype == np.float64
            assert plan.warnings == ("External raw data file missing: missing.raw.",)
            with pytest.raises(FileOpenError) as info:
                slicer.read(handle, ReadRequest("/gone"))
            assert "missing.raw" in str(info.value)
            assert budget.used(READ_SCRATCH) == 0
    finally:
        os.chdir(cwd)


def test_missing_external_raw_segment_warns(tmp_path: Path, budget: MemoryBudget) -> None:
    first = np.arange(8, dtype="<f8")
    (tmp_path / "part0.raw").write_bytes(first.tobytes())
    with h5py.File(tmp_path / "ext.h5", "w") as f:
        f.create_dataset(
            "split", shape=(16,), dtype="<f8", external=[("part0.raw", 0, 64), ("part1.raw", 0, 64)]
        )
    slicer = Slicer(budget)
    with opened(tmp_path / "ext.h5", budget) as handle:
        plan = slicer.plan(handle, ReadRequest("/split", slice(0, 8)))
        assert plan.warnings == ("External raw data file missing: part1.raw.",)
        # HDF5 opens every segment's file for any read, so even the first half fails.
        for sel in (slice(0, 8), slice(4, 12)):
            with pytest.raises(FileOpenError) as info:
                slicer.read(handle, ReadRequest("/split", sel))
            assert info.value.errno == errno.ENOENT
            assert "part1.raw" in str(info.value)
        assert budget.used(READ_SCRATCH) == 0
        (tmp_path / "part1.raw").write_bytes(first[::-1].tobytes())
        handle.refresh()
        with slicer.read(handle, ReadRequest("/split")) as result:
            np.testing.assert_array_equal(result.array, np.concatenate([first, first[::-1]]))
            assert result.warnings == ()


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions (root reads any file)",
)
def test_unreadable_external_raw_file(tmp_path: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    raw = tmp_path / "ext.raw"
    raw.write_bytes(np.arange(2, dtype="<f8").tobytes())
    with h5py.File(tmp_path / "ext.h5", "w") as f:
        f.create_dataset("ext", shape=(2,), dtype="<f8", external=[("ext.raw", 0, 16)])
    raw.chmod(0)
    try:
        with opened(tmp_path / "ext.h5", budget) as handle:
            for use_cache in (True, False):
                with pytest.raises(FileOpenError) as denied:
                    slicer.read(handle, ReadRequest("/ext", use_cache=use_cache))
                assert denied.value.errno == errno.EACCES
                assert "ext.raw" in str(denied.value)
                assert "ermission" in str(denied.value)
                assert denied.value.hint is not None
            raw.chmod(0o644)
            assert fetch(slicer, handle, ReadRequest("/ext")).tolist() == [0.0, 1.0]
    finally:
        raw.chmod(0o644)


def test_reading_through_soft_and_external_links(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    values = np.arange(24.0).reshape(4, 6)
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f.create_dataset("data", data=values, chunks=(3, 4))
    with h5py.File(tmp_path / "main.h5", "w") as f:
        f.create_dataset("local", data=values * 2)
        f["soft"] = h5py.SoftLink("/local")
        f["soft2"] = h5py.SoftLink("soft")
        f["ext"] = h5py.ExternalLink("other.h5", "/data")
    with opened(tmp_path / "main.h5", budget) as handle:
        for path in ("/soft", "/soft2"):
            np.testing.assert_array_equal(
                fetch(slicer, handle, ReadRequest(path, 2)), values[2] * 2
            )
        np.testing.assert_array_equal(
            fetch(slicer, handle, ReadRequest("/ext", (slice(1, 3),))), values[1:3]
        )
        assert slicer.info(handle, "/ext").link is not None
        assert slicer.snippet(ReadRequest("/ext", (slice(1, 3),))) == 'f["/ext"][1:3]'


# ---------------------------------------------------------------------------------- cache
@pytest.fixture
def chunked_file(tmp_path: Path) -> Path:
    path = tmp_path / "chunked.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "x",
            data=np.arange(400 * 30, dtype="<f8").reshape(400, 30),
            chunks=(50, 8),
            compression="gzip",
        )
        f.create_dataset("c", data=np.arange(400 * 30, dtype=">i8").reshape(400, 30))
    return path


@pytest.mark.parametrize("path", ["/x", "/c"])
def test_second_read_is_all_cache_hits(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer, path: str
) -> None:
    values = np.arange(400 * 30).reshape(400, 30)
    request = ReadRequest(path, (slice(30, 230), slice(5, 25)))
    with opened(chunked_file, budget) as handle:
        first = slicer.read(handle, request)
        assert first.cache_hits == 0
        assert first.plan_blocks >= 1
        guard.reset_read_counts()
        second = slicer.read(handle, request)
        assert reads() == 0
        assert second.cache_hits == second.plan_blocks == first.plan_blocks
        np.testing.assert_array_equal(second.array, values[30:230, 5:25])
        second.array[0, 0] = -1  # the caller owns the result; the cache is unaffected
        third = slicer.read(handle, request)
        assert third.array[0, 0] == values[30, 5]
        for result in (first, second, third):
            result.release()
        assert len(slicer.cache) == first.plan_blocks
        handle.refresh()
        assert len(slicer.cache) == 0  # entries of the old generation are dropped
        fourth = slicer.read(handle, request)
        assert fourth.cache_hits == 0
        np.testing.assert_array_equal(fourth.array, values[30:230, 5:25])
        fourth.release()


@pytest.mark.parametrize("path", ["/x", "/c"])
def test_scrolling_by_one_row_reuses_blocks(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer, path: str
) -> None:
    values = np.arange(400 * 30).reshape(400, 30)
    with opened(chunked_file, budget) as handle:
        for start in range(120, 126):
            request = ReadRequest(
                path, (slice(start, start + 40), slice(None)), target_block_bytes=4096
            )
            with slicer.read(handle, request) as result:
                np.testing.assert_array_equal(result.array, values[start : start + 40])
                assert result.plan_blocks >= 3
                if start > 120:  # at most one new block (the one scrolled into) is read
                    assert result.cache_hits >= result.plan_blocks - 1


def test_uncached_reads_bypass_the_cache(chunked_file: Path, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    values = np.arange(400 * 30).reshape(400, 30)
    with opened(chunked_file, budget) as handle:
        request = ReadRequest("/x", (slice(3, 300, 7), 4), use_cache=False)
        plan = slicer.plan(handle, request)
        assert plan.direct
        assert plan.cost.block_bytes == 0
        np.testing.assert_array_equal(fetch(slicer, handle, request), values[3:300:7, 4])
        assert len(slicer.cache) == 0
        assert not slicer.plan(handle, ReadRequest("/x")).direct


def test_invalidate_forgets_the_file(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(chunked_file, budget) as handle:
        info = slicer.info(handle, "/x")
        assert slicer.info(handle, "/x") is info
        fetch(slicer, handle, ReadRequest("/x"))
        assert len(slicer.cache) > 0
        assert budget.used(BLOCK_CACHE) > 0
        slicer.invalidate(handle)
        assert len(slicer.cache) == 0
        assert budget.used(BLOCK_CACHE) == 0
        assert slicer.info(handle, "/x") is not info
        handle.refresh()
        assert slicer.info(handle, "/x") is not info


def test_shared_cache_and_entry_accounting(chunked_file: Path, budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    slicer = Slicer(budget, cache)
    assert slicer.cache is cache
    assert slicer.budget is budget
    with opened(chunked_file, budget) as handle:
        fetch(slicer, handle, ReadRequest("/x", slice(0, 50)))
        assert cache.stats.inserts == 4  # one chunk row: 4 column chunks
    cache.close()


# --------------------------------------------------------------------------------- budget
def test_metadata_snapshots_share_types_and_are_accounted(tmp_path: Path) -> None:
    # Each NodeInfo of a wide compound holds its whole type description (1.5 MB for 2,000
    # fields): 60 datasets of one committed type held 89.7 MB outside the budget.
    fields = 400
    wide = np.dtype([(f"c{i:04d}", "<f4") for i in range(fields)])
    other = np.dtype([(f"d{i:04d}", "<f4") for i in range(fields)])
    path = tmp_path / "wide.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f["T"] = wide
        for i in range(12):
            f.create_dataset(f"w{i:02d}", shape=(4,), dtype=f["T"])
        for i in range(12):
            f.create_dataset(f"o{i:02d}", shape=(4,), dtype=other)
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    with opened(path, budget) as handle:
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            slicer.info(handle, "/w00")
            gc.collect()
            held_first = tracemalloc.get_traced_memory()[0] - base
            for i in range(1, 12):
                slicer.info(handle, f"/w{i:02d}")
            gc.collect()
            held_rest = tracemalloc.get_traced_memory()[0] - base - held_first
        finally:
            tracemalloc.stop()
        assert held_rest < held_first // 2  # 11 more snapshots, still one type description
        accounted = budget.used(DECODED_STRINGS)
        assert (held_first + held_rest) // 2 < accounted < 2 * (held_first + held_rest)
        first, last = slicer.info(handle, "/w00"), slicer.info(handle, "/w11")
        assert first.dtype_info is last.dtype_info
        for i in range(12):
            slicer.info(handle, f"/o{i:02d}")
        assert first.dtype_info is not slicer.info(handle, "/o00").dtype_info
        assert accounted < budget.used(DECODED_STRINGS) < 3 * accounted  # one more type
        slicer.invalidate(handle)
        assert budget.used(DECODED_STRINGS) == 0


def test_metadata_snapshots_stay_within_their_account(tmp_path: Path) -> None:
    fields = 400
    path = tmp_path / "types.h5"
    with h5py.File(path, "w") as f:
        for i in range(12):  # 12 different wide types
            dtype = np.dtype([(f"t{i}_{j:04d}", "<f4") for j in range(fields)])
            f.create_dataset(f"d{i:02d}", data=np.zeros(3, dtype=dtype))
    budget = MemoryBudget(32 * MiB)  # 1.6 MB for decoded strings: a few such types
    slicer = Slicer(budget)
    limit = budget.limit(DECODED_STRINGS)
    with opened(path, budget) as handle:
        for _ in range(2):
            for i in range(12):
                info = slicer.info(handle, f"/d{i:02d}")
                assert info.dtype_info is not None
                assert info.dtype_info.fields[0].name == f"t{i}_0000"
                assert 0 < budget.used(DECODED_STRINGS) <= limit
                out = fetch(slicer, handle, ReadRequest(f"/d{i:02d}", fields=(f"t{i}_0001",)))
                assert out.tolist() == [(0.0,)] * 3
        assert budget.snapshot().over_limit == ()
        budget.set_total(24 * MiB)  # the account shrinks: the next use trims the snapshots
        slicer.info(handle, "/d00")
        assert budget.used(DECODED_STRINGS) <= budget.limit(DECODED_STRINGS)
    assert budget.used(DECODED_STRINGS) == 0  # forgotten when the file closed


def test_lease_holds_the_output_until_released(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(chunked_file, budget) as handle:
        baseline = budget.used(READ_SCRATCH)
        budget.reset_peaks()
        result = slicer.read(handle, ReadRequest("/x", (slice(0, 333), slice(2, 29))))
        assert budget.peak(READ_SCRATCH) - baseline <= result.cost.peak
        assert result.lease.nbytes == result.array.nbytes == budget.used(READ_SCRATCH) - baseline
        result.release()
        result.release()  # idempotent
        assert budget.used(READ_SCRATCH) == baseline
        with slicer.read(handle, ReadRequest("/c", slice(0, 10))) as result:
            assert budget.used(READ_SCRATCH) == baseline + result.array.nbytes
        assert budget.used(READ_SCRATCH) == baseline


def test_vlen_lease_is_the_measured_size(
    dtype_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(dtype_file, budget) as handle, slicer.read(handle, ReadRequest("/utf8")) as result:
        assert result.lease.nbytes > result.array.nbytes  # the bytes objects are counted
        assert result.cost.approximate


def test_tiny_budget_shrinks_blocks_and_stays_correct(tmp_path: Path) -> None:
    values = np.arange(1 << 20, dtype="<f8").reshape(4096, 256)
    with h5py.File(tmp_path / "big.h5", "w") as f:
        f.create_dataset("x", data=values)
    budget = MemoryBudget(40 * MiB)
    slicer = Slicer(budget)
    with opened(tmp_path / "big.h5", budget) as handle:
        slicer.info(handle, "/x")
        # memory held elsewhere (plots, other files) leaves 8 MiB for the read
        held = budget.reserve(PLOT_BUFFERS, headroom(budget) - 8 * MiB, borrow=True)
        room = headroom(budget)
        rows = (room - 300 * KiB) // (256 * 8)
        assert 0 < rows < 4096
        request = ReadRequest("/x", (slice(0, rows),))
        plan = slicer.plan(handle, request)
        assert plan.blocks is not None
        assert MIN_BLOCK_BYTES <= plan.blocks.target_bytes < BLOCK_TARGET_BYTES
        assert plan.cost.peak <= room
        with slicer.read(handle, request) as result:
            np.testing.assert_array_equal(result.array, values[:rows])
            assert result.plan_blocks == plan.cost.n_blocks > 1
        held.release()


def test_refusals_happen_before_any_data_call(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "huge.h5", "w") as f:
        f.create_dataset("contig", shape=(10**9,), dtype="<f8", fillvalue=5.0)
        f.create_dataset(
            "bigchunk", shape=(8192, 8192), dtype="<f8", chunks=(4096, 4096), compression="gzip"
        )
        f.create_dataset("small", data=np.arange(100.0), chunks=(10,))
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with opened(tmp_path / "huge.h5", budget) as handle:
        guard.reset_read_counts()
        with pytest.raises(BudgetExceededError) as exceeded:
            slicer.read(handle, ReadRequest("/contig", slice(0, 10**8)))
        assert exceeded.value.needed == 8 * 10**8
        assert exceeded.value.hint is not None
        assert "Select fewer" in exceeded.value.hint
        assert f"output {fmt_bytes(8 * 10**8)}" in exceeded.value.detail
        with pytest.raises(ChunkTooLargeError) as too_large:
            slicer.read(handle, ReadRequest("/bigchunk", (0, slice(0, 4))))
        assert str(too_large.value) == (
            f"Chunk too large for memory budget ({fmt_bytes(128 * MiB)} chunk, "
            f"{fmt_bytes(64 * MiB)} budget)"
        )
        with pytest.raises(ChunkTooLargeError):
            slicer.plan(handle, ReadRequest("/bigchunk", (0, slice(0, 4))))
        with pytest.raises(ChunkTooLargeError):
            slicer.iter_blocks(handle, ReadRequest("/bigchunk", (0, slice(0, 4))))
        plan = slicer.plan(
            handle, ReadRequest("/bigchunk", (0, slice(0, 4)), allow_temporary_budget=1 * GiB)
        )
        assert plan.cost.decompress_bytes == 2 * 128 * MiB
        budget.reset_peaks()
        approved = ReadRequest("/bigchunk", (0, slice(0, 4)), allow_temporary_budget=1 * GiB)
        with slicer.read(handle, approved) as result:  # reserved with force: beyond the total
            assert result.array.tolist() == [0.0] * 4
            assert result.fill_blocks == 1  # the chunk was never written: nothing decoded
            assert budget.used(READ_SCRATCH) == result.array.nbytes
        assert budget.peak(READ_SCRATCH) >= plan.cost.peak > budget.total
        with pytest.raises(ReadTooExpensiveError):
            slicer.read(handle, ReadRequest("/small", max_total_work=100))
        assert reads() == 0
        assert budget.used(READ_SCRATCH) == 0
        with slicer.read(handle, ReadRequest("/contig", slice(10**9 - 3, None))) as result:
            assert result.array.tolist() == [5.0, 5.0, 5.0]


def test_request_validation() -> None:
    with pytest.raises(TypeError):
        ReadRequest(b"/x")  # type: ignore[arg-type]
    with pytest.raises(SelectionError):
        ReadRequest("/x", allow_temporary_budget=-1)
    with pytest.raises(SelectionError):
        ReadRequest("/x", target_block_bytes=0)
    with pytest.raises(SelectionError):
        ReadRequest("/x", max_total_work=-5)
    with pytest.raises(TypeError):
        ReadRequest("/x", block_axis=1.5)  # type: ignore[arg-type]
    request = ReadRequest("/x", fields=["b", "a"], block_axis=np.int64(1))  # type: ignore[arg-type]
    assert request.fields == ("b", "a")
    assert type(request.block_axis) is int


# ------------------------------------------------------------------------------ fill values
@pytest.fixture
def sparse_file(tmp_path: Path) -> Path:
    path = tmp_path / "sparse.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "s",
            shape=(1000, 100),
            dtype="<f8",
            chunks=(100, 30),
            fillvalue=-1.0,
            compression="gzip",
        )
        d[200:300, 30:60] = 7.0  # exactly chunk (2, 1)
        d[995:, 95:] = 3.0  # inside the partial edge chunk (9, 3)
        f.create_dataset("default", shape=(50,), dtype="<i2", chunks=(10,))
        rec = np.dtype([("a", "<i4"), ("b", ">f4")])
        fill = np.array((5, 2.5), rec)
        f.create_dataset("rec", shape=(40,), dtype=rec, chunks=(10,), fillvalue=fill)
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk((10,))
        dcpl.set_fill_time(h5d.FILL_TIME_NEVER)
        dsid = h5d.create(f.id, b"never", h5t.IEEE_F64LE, h5s.create_simple((30,)), dcpl=dcpl)
        dsid.close()
        huge = f.create_dataset("huge", shape=(2**40,), dtype="<f4", chunks=(2**16,), fillvalue=0.5)
        huge[2**40 - 3 :] = [1.0, 2.0, 3.0]
        f.create_dataset("strings", shape=(20,), dtype=h5py.string_dtype(), chunks=(5,))
    return path


def expected_sparse() -> np.ndarray[Any, Any]:
    expected = np.full((1000, 100), -1.0)
    expected[200:300, 30:60] = 7.0
    expected[995:, 95:] = 3.0
    return expected


def test_unwritten_chunks_come_from_the_fill_value(
    sparse_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    expected = expected_sparse()
    with opened(sparse_file, budget) as handle:
        guard.reset_read_counts()
        with slicer.read(handle, ReadRequest("/s", (slice(0, 200), slice(None)))) as result:
            assert (result.array == -1.0).all()
            assert result.fill_blocks == result.plan_blocks == 2 * 4
        assert getitem_calls() == 0
        assert len(slicer.cache) == 0
        for use_cache in (True, False):
            for sel in (None, (slice(150, 1000, 3), slice(20, 100, 7)), (250, slice(None))):
                request = ReadRequest("/s", sel, use_cache=use_cache)
                with slicer.read(handle, request) as result:
                    np.testing.assert_array_equal(result.array, reference(expected, sel))
                    assert 0 < result.fill_blocks < result.plan_blocks
        streamed = np.empty((1000, 100))
        for dest, values in slicer.iter_blocks(handle, ReadRequest("/s")):
            streamed[dest] = values
        np.testing.assert_array_equal(streamed, expected)


def test_default_compound_and_never_fill(
    sparse_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(sparse_file, budget) as handle:
        guard.reset_read_counts()
        with slicer.read(handle, ReadRequest("/default")) as result:
            assert result.array.tolist() == [0] * 50
            assert result.fill_blocks == 5
        rec = fetch(slicer, handle, ReadRequest("/rec", slice(5, 25), fields=("b", "a")))
        assert rec.dtype.names == ("b", "a")
        assert rec.dtype["b"].isnative
        assert rec["a"].tolist() == [5] * 20
        assert rec["b"].tolist() == [2.5] * 20
        assert getitem_calls() == 0
        with slicer.read(handle, ReadRequest("/never")) as result:
            assert result.fill_blocks == 0  # fill time "never": HDF5 decides what it reads
        assert getitem_calls() > 0
        strings = fetch(slicer, handle, ReadRequest("/strings"))  # object data is always read
        assert strings.shape == (20,)


def junk_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``np.empty`` hand out memory full of junk, as a recycled buffer may hold."""
    real_empty = np.empty

    def empty(shape: Any, dtype: Any = float, order: Any = "C", **kwargs: Any) -> Any:
        arr = real_empty(shape, dtype, order, **kwargs)
        if not arr.dtype.hasobject and arr.size:
            arr.ravel(order="K").view(np.uint8).fill(0x5A)
        return arr

    monkeypatch.setattr(np, "empty", empty)


def test_fill_time_never_reads_zeros_on_every_path(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With fill time "never", HDF5 writes nothing into the output for storage that was never
    # written: what the Slicer returns there must not be whatever its buffer held before.
    path = tmp_path / "never.h5"
    c32 = getattr(h5t, "COMPLEX_IEEE_F16LE", None)
    with h5py.File(path, "w") as f:
        chunked = f.create_dataset(
            "chunked", shape=(4096,), dtype="<f8", chunks=(1024,), fill_time="never"
        )
        chunked[:1024] = 1.0
        f.create_dataset("contig", shape=(4096,), dtype="<f8", fill_time="never")
        if c32 is not None:  # read member by member through DatasetID.read
            dcpl = h5p.create(h5p.DATASET_CREATE)
            dcpl.set_chunk((64,))
            dcpl.set_fill_time(h5d.FILL_TIME_NEVER)
            dsid = h5d.create(f.id, b"c32", c32, h5s.create_simple((256,)), dcpl=dcpl)
            dsid.close()
    junk_empty(monkeypatch)
    names = ["/chunked", "/contig"] + (["/c32"] if c32 is not None else [])
    with opened(path, budget) as handle:
        for name in names:
            for use_cache in (False, True):
                request = ReadRequest(name, slice(1024 if name != "/c32" else 64, None))
                out = fetch(slicer, handle, replace(request, use_cache=use_cache))
                assert np.count_nonzero(out) == 0, (name, use_cache)
        edge = fetch(slicer, handle, ReadRequest("/chunked", slice(1020, 1028), use_cache=False))
        assert edge.tolist() == [1.0] * 4 + [0.0] * 4


def test_huge_indices_are_exact(sparse_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    with opened(sparse_file, budget) as handle:
        guard.reset_read_counts()
        with slicer.read(handle, ReadRequest("/huge", slice(2**33, 2**33 + 5))) as result:
            assert result.array.tolist() == [0.5] * 5
            assert result.fill_blocks == 1
        assert getitem_calls() == 0
        assert fetch(slicer, handle, ReadRequest("/huge", -1)).tolist() == 3.0
        tail = fetch(slicer, handle, ReadRequest("/huge", slice(2**40 - 5, None, 2)))
        assert tail.tolist() == [0.5, 1.0, 3.0]
        assert slicer.snippet(ReadRequest("/huge", slice(2**40 - 5, None, 2))) == (
            'f["/huge"][1_099_511_627_771::2]'
        )


class _CountingId:
    """A DatasetID that counts calls of the chunk-index functions it forwards."""

    COUNTED = ("get_chunk_info_by_coord", "get_chunk_info", "get_num_chunks", "chunk_iter")

    def __init__(self, dsid: Any, counts: dict[str, int]) -> None:
        self._dsid = dsid
        self._counts = counts

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._dsid, name)
        if name not in self.COUNTED:
            return attr

        def counted(*args: Any, **kwargs: Any) -> Any:
            self._counts[name] = self._counts.get(name, 0) + 1
            return attr(*args, **kwargs)

        return counted


class _CountingDataset:
    def __init__(self, dataset: Any, counts: dict[str, int]) -> None:
        self._dataset = dataset
        self.id = _CountingId(dataset.id, counts)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __getitem__(self, selection: Any) -> Any:
        return self._dataset[selection]


def test_unwritten_chunks_are_found_without_walking_the_index_per_chunk(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H5Dget_chunk_info_by_coord walks the chunk index up to the chunk it looks for (909 us
    # for the last of 20,000 chunks in a fixed array): asked once per chunk, a full read of n
    # chunks cost O(n²). The written chunks are listed once per file generation instead.
    n = 4000
    values = np.arange(n, dtype="<f8")
    unwritten = np.arange(0, n, 7)
    expected = values.copy()
    expected[unwritten] = -1.0
    written = np.setdiff1d(np.arange(n), unwritten)
    path = tmp_path / "tiny_chunks.h5"
    with h5py.File(path, "w", libver="latest") as f:  # a fixed-array chunk index
        dataset = f.create_dataset("t", shape=(n,), dtype="<f8", chunks=(1,), fillvalue=-1.0)
        for run in np.split(written, np.flatnonzero(np.diff(written) != 1) + 1):
            dataset[run[0] : run[-1] + 1] = values[run[0] : run[-1] + 1]
        grid = f.create_dataset(
            "gz", shape=(40, 100), dtype="<f8", chunks=(4, 10), fillvalue=-1.0, compression="gzip"
        )
        grid[:20] = values.reshape(40, 100)[:20]
        f.create_dataset("full", data=values, chunks=(10,), fillvalue=-1.0)
    counts: dict[str, int] = {}
    with opened(path, budget) as handle:
        real = handle.dataset_for_read
        monkeypatch.setattr(handle, "dataset_for_read", lambda p: _CountingDataset(real(p), counts))
        for use_cache in (False, True, False):
            with slicer.read(handle, ReadRequest("/t", use_cache=use_cache)) as result:
                np.testing.assert_array_equal(result.array, expected)
                assert result.fill_blocks == len(unwritten)
        assert counts.get("get_chunk_info_by_coord", 0) == counts.get("get_chunk_info", 0) == 0
        assert counts["chunk_iter"] == 1  # once per file generation
        with slicer.read(handle, ReadRequest("/full", use_cache=False)) as result:
            np.testing.assert_array_equal(result.array, values)  # every chunk written
            assert result.fill_blocks == 0
        assert counts["chunk_iter"] == 1  # so nothing to list
        # A filtered dataset: chunks counted by HDF5, as their stored size says nothing.
        gz = values.reshape(40, 100).copy()
        gz[20:] = -1.0
        sel = (slice(3, 37, 2), slice(None))
        with slicer.read(handle, ReadRequest("/gz", sel, use_cache=False)) as result:
            np.testing.assert_array_equal(result.array, gz[sel])
            assert result.fill_blocks == 4 * 10  # rows 21-35 in chunk rows 5-8
        assert counts["chunk_iter"] == 2
        assert counts["get_num_chunks"] == 1
        handle.refresh()  # a new generation lists its chunks again
        np.testing.assert_array_equal(fetch(slicer, handle, ReadRequest("/t")), expected)
        assert counts["chunk_iter"] == 3
        # More written chunks than are worth listing: HDF5 itself reads the rest as fill.
        monkeypatch.setattr(slicer_module, "MAX_INDEXED_CHUNKS", 100)
        handle.refresh()
        with slicer.read(handle, ReadRequest("/t", use_cache=False)) as result:
            np.testing.assert_array_equal(result.array, expected)
            assert result.fill_blocks == 0
        assert counts["chunk_iter"] == 3
        assert counts.get("get_chunk_info_by_coord", 0) == 0


def test_swmr_reads_take_unwritten_chunks_from_hdf5(
    sparse_file: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An SWMR writer may write any chunk at any time: a list of written chunks would go stale.
    monkeypatch.setattr(LocalH5File, "is_swmr", property(lambda _self: True))
    with opened(sparse_file, budget) as handle, slicer.read(handle, ReadRequest("/s")) as result:
        np.testing.assert_array_equal(result.array, expected_sparse())
        assert result.fill_blocks == 0


# ------------------------------------------------------------------------- vlen estimator
def test_vlen_estimator_probes_then_follows_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = 20_000
    short, long = b"x" * 10, b"y" * 1000
    with h5py.File(tmp_path / "notes.h5", "w") as f:
        d = f.create_dataset("notes", shape=(rows,), dtype=h5py.string_dtype(), chunks=(rows,))
        d[:100] = [short] * 100
        d[100:] = [long] * (rows - 100)
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    seen: list[Block] = []
    original = Slicer._read_block

    def spy(self: Slicer, ctx: Any, block: Block) -> np.ndarray[Any, Any]:
        seen.append(block)
        return original(self, ctx, block)

    monkeypatch.setattr(Slicer, "_read_block", spy)

    def payload(values: list[bytes]) -> float:
        arr = np.array(values, dtype=object)
        return (measure_object_bytes(arr) - arr.nbytes) / len(values)

    with opened(tmp_path / "notes.h5", budget) as handle:
        plan = slicer.plan(handle, ReadRequest("/notes"))
        assert seen == []  # plan() never reads values: it assumes DEFAULT_OBJECT_BYTES
        assert slicer.vlen_estimate(handle, "/notes") is None
        assert plan.cost.approximate
        assert plan.blocks is not None
        per_row = 8 + DEFAULT_OBJECT_BYTES
        parts = math.ceil(rows / (BLOCK_TARGET_BYTES // per_row))
        default_rows = math.ceil(rows / parts)
        assert plan.blocks.rows_per_block == default_rows
        with slicer.read(handle, ReadRequest("/notes", slice(0, 50))) as result:
            assert result.array.tolist() == [short] * 50
        probes = [b for b in seen if b.chunk is None]
        assert [b.nelems for b in probes] == [1, VLEN_PROBE_ELEMENTS - 1]
        blocks = [b for b in seen if b.chunk is not None]
        assert len(blocks) == 1  # the probe said 10-byte strings: the whole chunk fits 2 MB
        block_rows = blocks[0].nelems
        sample = payload([short] * 100 + [long] * (block_rows - 100))
        expected = 0.75 * payload([short] * 64) + 0.25 * sample  # moving average after the probe
        estimate = slicer.vlen_estimate(handle, "/notes")
        assert estimate == pytest.approx(expected)
        replanned = slicer.plan(handle, ReadRequest("/notes"))
        assert replanned.blocks is not None
        assert replanned.blocks.rows_per_block < default_rows  # capped by bytes, not rows
        target_rows = BLOCK_TARGET_BYTES // (8 + math.ceil(expected))
        assert replanned.blocks.rows_per_block == math.ceil(rows / math.ceil(rows / target_rows))


def test_vlen_cached_block_bytes_are_near_the_target(tmp_path: Path) -> None:
    rows = 30_000
    with h5py.File(tmp_path / "notes.h5", "w") as f:
        f.create_dataset(
            "notes",
            data=np.array([b"z" * 200] * rows, dtype=object),
            dtype=h5py.string_dtype(),
            chunks=(rows,),
        )
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    with opened(tmp_path / "notes.h5", budget) as handle:
        slicer.read(handle, ReadRequest("/notes", slice(0, 10))).release()  # probe
        with slicer.read(handle, ReadRequest("/notes")) as result:
            assert result.plan_blocks > 1
        stats = slicer.cache.stats
        per_block = stats.bytes / stats.entries
        assert 0.4 * BLOCK_TARGET_BYTES <= per_block <= 1.6 * BLOCK_TARGET_BYTES


# ------------------------------------------------------------------------------ iter_blocks
def test_iter_blocks_reassembles_the_read(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    values = np.arange(400 * 30).reshape(400, 30)
    with opened(chunked_file, budget) as handle:
        for sel in (None, (slice(7, 390, 4), slice(3, 30, 5)), (slice(None), 17), (5, 6)):
            for use_cache in (True, False):
                request = ReadRequest("/x", sel, use_cache=use_cache)
                plan = slicer.plan(handle, request)
                assert plan.norm is not None
                out = np.empty(plan.norm.out_shape)
                count = 0
                assert plan.blocks is not None
                one_block = 8 * plan.blocks.max_block_nelems
                bound = one_block + plan.cost.decompress_bytes + plan.cost.conversion_bytes
                for dest, block in slicer.iter_blocks(handle, request):
                    assert not block.flags.writeable
                    assert 0 < budget.used(READ_SCRATCH) <= bound
                    out[dest] = block
                    count += 1
                assert count == plan.cost.n_blocks
                np.testing.assert_array_equal(out, reference(values, sel))
                assert budget.used(READ_SCRATCH) == 0


def test_iter_blocks_releases_on_early_close(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(chunked_file, budget) as handle:
        stream = slicer.iter_blocks(handle, ReadRequest("/x"))
        assert budget.used(READ_SCRATCH) == 0  # nothing reserved before the first block
        next(stream)
        assert budget.used(READ_SCRATCH) > 0
        stream.close()
        assert budget.used(READ_SCRATCH) == 0


def test_iter_blocks_never_allocates_the_output(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "big.h5", "w") as f:
        f.create_dataset("x", shape=(8 * 2**20,), dtype="<f8", fillvalue=1.5)  # 64 MiB, unwritten
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with opened(tmp_path / "big.h5", budget) as handle:
        request = ReadRequest("/x", use_cache=False)
        with pytest.raises(BudgetExceededError):
            slicer.plan(handle, request)  # the output alone does not fit this budget
        gc.collect()
        tracemalloc.start()
        try:
            total = 0
            for _dest, block in slicer.iter_blocks(handle, request):
                assert (block == 1.5).all()
                total += block.size
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert total == 8 * 2**20
        assert peak < 8 * MiB  # one 2 MiB block at a time, never the 64 MiB output


def test_refresh_during_iteration_stops_it(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(chunked_file, budget) as handle:
        stream = slicer.iter_blocks(handle, ReadRequest("/x", use_cache=False))
        next(stream)
        handle.refresh()
        with pytest.raises(TinyH5Error, match="refreshed or closed"):
            next(stream)
        assert budget.used(READ_SCRATCH) == 0


# ------------------------------------------------------------------------- dead files
def test_deleted_while_open(
    tmp_path: Path, chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    copy = tmp_path / "copy.h5"
    shutil.copyfile(chunked_file, copy)
    handle = open_file(copy, budget)
    try:
        fetch(slicer, handle, ReadRequest("/x", slice(0, 5)))
        if sys.platform == "win32":
            pytest.skip("an open file cannot be deleted on Windows")
        os.remove(copy)
        guard.reset_read_counts()
        with pytest.raises(FileGoneError):
            slicer.read(handle, ReadRequest("/x", slice(0, 5)))
        with pytest.raises(FileGoneError):
            slicer.plan(handle, ReadRequest("/x"))
        assert reads() == 0
    finally:
        handle.close()


def test_file_overwritten_in_place_is_reported(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    # Copying another version over the open file keeps its inode, so the handle is still
    # "alive"; HDF5 would go on reading at the addresses it knew and return values of neither
    # version without any error (measured: -97000.0 where 100000.0 or -100000.0 was due).
    n = 200_000
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(n, dtype="<f8"))
    with h5py.File(tmp_path / "v2.h5", "w") as f:
        f.create_dataset("pad", data=np.zeros(3000))
        f.create_dataset("x", data=-np.arange(n, dtype="<f8"))
    request = ReadRequest("/x", slice(100_000, 100_004))
    expected = np.arange(100_000, 100_004, dtype="<f8")
    with opened(path, budget) as handle:
        np.testing.assert_array_equal(fetch(slicer, handle, request), expected)
        assert len(slicer.cache) > 0
        try:
            shutil.copyfile(tmp_path / "v2.h5", path)
        except PermissionError:
            if sys.platform == "win32":
                pytest.skip("Windows refused to overwrite a file that is open")
            raise
        assert handle.alive()
        assert handle.modified()
        guard.reset_read_counts()
        for attempt in (request, replace(request, use_cache=False)):
            with pytest.raises(FileChangedError) as changed:
                slicer.read(handle, attempt)
            assert "data.h5" in str(changed.value)
            assert changed.value.hint is not None
            assert "Refresh" in changed.value.hint
        with pytest.raises(FileChangedError):
            slicer.plan(handle, request)
        with pytest.raises(FileChangedError):
            slicer.iter_blocks(handle, request)
        assert reads() == 0
        assert len(slicer.cache) == 0  # blocks of the old contents are dropped
        assert budget.used(READ_SCRATCH) == 0
        handle.refresh()
        np.testing.assert_array_equal(fetch(slicer, handle, request), -expected)


def append_bytes(path: Path, data: bytes) -> None:
    try:
        with path.open("ab") as fh:
            fh.write(data)
    except PermissionError:
        if sys.platform == "win32":
            pytest.skip("Windows refused to append to a file that is open")
        raise


def test_file_changed_during_a_streamed_read_stops_it(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(10_000.0), chunks=(1000,))
    monkeypatch.setattr(slicer_module, "CHANGE_CHECK_SECONDS", 0.0, raising=False)
    with opened(path, budget) as handle:
        request = ReadRequest("/x", use_cache=False, target_block_bytes=8000)
        stream = slicer.iter_blocks(handle, request)
        _dest, values = next(stream)
        assert values.tolist() == list(range(1000))
        append_bytes(path, b"\0" * 64)  # a copy still in progress
        with pytest.raises(FileChangedError):
            next(stream)
        assert budget.used(READ_SCRATCH) == 0


def test_swmr_files_may_change_while_open(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An SWMR writer changes the file's size and time all along: not an error, Refresh shows
    # what it appended.
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(100.0), chunks=(10,))
    monkeypatch.setattr(LocalH5File, "is_swmr", property(lambda _self: True))
    with opened(path, budget) as handle:
        append_bytes(path, b"\0" * 64)
        assert handle.modified()
        tail = fetch(slicer, handle, ReadRequest("/x", slice(95, None)))
        np.testing.assert_array_equal(tail, np.arange(95.0, 100.0))


def test_closed_handle(chunked_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    handle = open_file(chunked_file, budget)
    fetch(slicer, handle, ReadRequest("/x", slice(0, 5)))
    assert len(slicer.cache) > 0
    handle.close()
    assert len(slicer.cache) == 0  # the Slicer forgets a file when its handle closes
    assert budget.used(BLOCK_CACHE) == 0
    with pytest.raises(TinyH5Error, match="closed"):
        slicer.read(handle, ReadRequest("/x", slice(0, 5)))
    slicer.invalidate(handle)
    assert len(slicer.cache) == 0


def test_a_dropped_slicer_releases_its_memory_while_the_handle_stays_open(
    chunked_file: Path, budget: MemoryBudget
) -> None:
    with opened(chunked_file, budget) as handle:
        for _ in range(3):
            slicer = Slicer(budget)
            fetch(slicer, handle, ReadRequest("/x", slice(0, 50)))
            assert budget.used(BLOCK_CACHE) > 0
            dropped = weakref.ref(slicer)
            del slicer
            gc.collect()
            assert dropped() is None  # the handle holds its listeners, not the Slicer
            assert budget.used(BLOCK_CACHE) == budget.used(DECODED_STRINGS) == 0
        handle.refresh()  # the listeners of the dropped Slicers unregister themselves
        assert handle._listeners_snapshot(close=True) == []
        assert handle._listeners_snapshot(close=False) == []


def test_close_returns_everything(chunked_file: Path, budget: MemoryBudget) -> None:
    shared = BlockCache(budget)
    with opened(chunked_file, budget) as handle:
        slicer = Slicer(budget)
        other = Slicer(budget, shared)
        for s in (slicer, other):
            fetch(s, handle, ReadRequest("/x", slice(0, 50)))
        assert len(shared) > 0
        slicer.close()
        slicer.close()  # idempotent
        assert len(slicer.cache) == 0
        assert slicer.cache.bytes_used == 0
        with pytest.raises(TinyH5Error, match="closed"):
            slicer.read(handle, ReadRequest("/x", slice(0, 5)))
        other.close()
        assert len(shared) > 0  # a cache it was given is not its own to clear
        assert budget.used(DECODED_STRINGS) == 0
        assert handle._listeners_snapshot(close=True) == []
    shared.clear()
    assert budget.used(BLOCK_CACHE) == 0


# --------------------------------------------------------------------------------- snippet
@pytest.mark.parametrize(
    ("request_", "text"),
    [
        (
            ReadRequest("/imu", slice(1_000_000, 1_000_100), ("ax", "ay")),
            'f["/imu"].fields(["ax", "ay"])[1_000_000:1_000_100]',
        ),
        (ReadRequest("/imu"), 'f["/imu"][:]'),
        (ReadRequest("imu//x/", (slice(None), slice(None))), 'f["/imu/x"][:]'),
        (ReadRequest("/imu", ()), 'f["/imu"][()]'),
        (ReadRequest("/m", (5, slice(None, None, 2), slice(-10, None))), 'f["/m"][5, ::2, -10:]'),
        (ReadRequest("/m", (np.int64(-1), slice(2, 3))), 'f["/m"][-1, 2:3]'),  # type: ignore[arg-type]
        (ReadRequest("/t", None, ("only",)), 'f["/t"].fields(["only"])[:]'),
        (ReadRequest("/it's", 10**10), 'f["/it\'s"][10_000_000_000]'),
        (ReadRequest('/say "hi"', 0), "f['/say \"hi\"'][0]"),
    ],
)
def test_snippet(request_: ReadRequest, text: str) -> None:
    snippet = Slicer(MemoryBudget(64 * MiB)).snippet(request_)
    assert snippet == text
    compile(snippet, "<snippet>", "eval")


def test_snippet_for_scalars_needs_the_handle(
    shapes_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(shapes_file, budget) as handle:
        assert slicer.snippet(ReadRequest("/scalar"), handle=handle) == 'f["/scalar"][()]'
        assert slicer.snippet(ReadRequest("/null"), handle=handle) == 'f["/null"][()]'
        assert slicer.snippet(ReadRequest("/data"), handle=handle) == 'f["/data"][:]'
    with pytest.raises(SelectionError):
        slicer.snippet(ReadRequest("/data", True))


# ----------------------------------------------------------------------------------- plan
def test_plan_reads_nothing_and_matches_read(
    chunked_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    with opened(chunked_file, budget) as handle:
        guard.reset_read_counts()
        request = ReadRequest("/x", (slice(10, 300), slice(None, None, 3)))
        plan = slicer.plan(handle, request)
        assert reads() == 0
        assert isinstance(plan, ReadPlan)
        assert plan.request is request
        assert plan.info.path == "/x"
        assert plan.mem_dtype == np.float64
        assert plan.norm is not None
        assert plan.norm.out_shape == (290, 10)
        assert plan.blocks is not None
        assert plan.cost.n_blocks == plan.blocks.n_blocks
        with slicer.read(handle, request) as result:
            assert result.cost == plan.cost
            assert result.plan_blocks == plan.cost.n_blocks


# ------------------------------------------------------------------------------- threads
def test_concurrent_reads(chunked_file: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    values = np.arange(400 * 30).reshape(400, 30)
    errors: list[BaseException] = []
    with opened(chunked_file, budget) as handle:

        def worker(offset: int) -> None:
            try:
                for start in range(offset, 300, 37):
                    got = fetch(slicer, handle, ReadRequest("/x", slice(start, start + 50)))
                    np.testing.assert_array_equal(got, values[start : start + 50])
            except BaseException as exc:  # reported in the main thread
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []
    assert budget.used(READ_SCRATCH) == 0


# ---------------------------------------------------------------------------------- memory
MEMORY_SCRIPT = r"""
import resource, sys
import numpy as np
import psutil
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import open_file
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB

budget = MemoryBudget(128 * MiB)
slicer = Slicer(budget)
handle = open_file(sys.argv[1], budget)
slicer.info(handle, "/x")
base = psutil.Process().memory_info().rss
result = slicer.read(handle, ReadRequest("/x"))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak *= 1 if sys.platform == "darwin" else 1024
if sys.platform.startswith("linux"):
    # Linux keeps in ru_maxrss the peak of the address space execve replaced: in a child of
    # fork or vfork, its parent's (pytest's) memory. VmHWM is this process's own peak.
    with open("/proc/self/status", encoding="ascii") as status:
        peak = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmHWM:"))
index = np.arange(0, result.array.size, 997)
ok = bool((result.array.reshape(-1)[index] == (index % 977) * 0.5).all())
print(result.array.nbytes, base, peak, int(ok))
"""


def test_budget_change_between_pool_calls_keeps_the_read_working(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The UI thread may change the budget at any time. The pool applies the change at its next
    # call by closing every pooled dataset, so a read must not use a dataset it fetched before
    # another pool call (it used to fail with "'/table' was closed before this operation could
    # finish").
    rec = np.dtype([("id", "<i8"), ("note", h5py.string_dtype())])
    data = np.array([(i, f"note {i}") for i in range(100)], dtype=rec)
    path = tmp_path / "table.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("table", data=data, chunks=(10,))
    calls = 0
    real_get = DatasetPool.get

    def get_then_change_budget(self: DatasetPool, name: str) -> Any:
        nonlocal calls
        dataset = real_get(self, name)
        calls += 1
        if calls == 1:
            budget.set_total(budget.total - MiB)  # as the UI thread would, right then
        return dataset

    monkeypatch.setattr(DatasetPool, "get", get_then_change_budget)
    with opened(path, budget) as handle:
        for fields in (("id",), ("id", "note")):
            calls = 0
            slicer.invalidate(handle)  # the dataset's type is looked at again
            out = fetch(slicer, handle, ReadRequest("/table", slice(0, 20), fields=fields))
            assert out["id"].tolist() == list(range(20))
        assert out["note"].tolist() == [f"note {i}".encode() for i in range(20)]


@pytest.mark.skipif(sys.platform == "win32", reason="uses resource.getrusage")
def test_rss_stays_within_the_budget(tmp_path: Path) -> None:
    """A 64 MiB read of compressed chunks at a 128 MiB budget, in a fresh process (so the peak
    is this read's: ``ru_maxrss``, on Linux ``VmHWM``): RSS grows by at most the budget + 15 %
    (measured: 99 MiB on macOS arm64)."""
    path = tmp_path / "mem.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "x",
            shape=(8192, 1024),
            dtype="<f8",
            chunks=(256, 1024),
            compression="gzip",
            compression_opts=1,
        )
        for i in range(0, 8192, 1024):
            d[i : i + 1024] = (np.arange(i * 1024, (i + 1024) * 1024) % 977).reshape(
                1024, 1024
            ) * 0.5
    proc = subprocess.run(
        [sys.executable, "-c", MEMORY_SCRIPT, str(path)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    nbytes, base, peak, ok = (int(v) for v in proc.stdout.split())
    assert nbytes == 64 * MiB
    assert ok == 1
    assert peak - base <= 128 * MiB * 1.15, f"RSS grew by {(peak - base) / MiB:.1f} MiB"


def test_stored_values_at_row_ten_billion(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    """Stored bytes at index 10**10 - 1 (huge_contig's datasets are unallocated, so its reads
    there are fill values only): a 10**10-row gzip dataset with only its last chunk written."""
    rows, chunk = 10**10, 125_000
    path = tmp_path / "tail.h5"
    with h5py.File(path, "w") as f:
        dset = f.create_dataset(
            "tail",
            shape=(rows,),
            dtype="<f8",
            chunks=(chunk,),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            fillvalue=-1.0,
        )
        dset[rows - chunk :] = np.arange(chunk, dtype="<f8")
        assert dset.id.get_storage_size() > 0
    with opened(path, budget) as handle:
        with slicer.read(handle, ReadRequest("/tail", (slice(rows - 100, rows),))) as result:
            np.testing.assert_array_equal(result.array, np.arange(chunk - 100, chunk, dtype="<f8"))
            assert result.cost.peak < 4 * MiB
        head = fetch(slicer, handle, ReadRequest("/tail", (slice(0, 100),)))
        assert head.shape == (100,)
        assert (head == -1.0).all()


def test_one_element_read_refused_for_memory_others_hold_says_so(
    tmp_path: Path, slicer: Slicer
) -> None:
    """When other holders use the whole budget, an 8-byte read is refused with the budget's
    hint: selecting fewer rows or columns cannot help."""
    path = tmp_path / "small.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(1000.0))
    budget = MemoryBudget(64 * MiB)
    reader = Slicer(budget)
    with opened(path, budget) as handle:
        held = budget.reserve(PLOT_BUFFERS, budget.available(), borrow=True)
        try:
            with pytest.raises(BudgetExceededError) as info:
                reader.plan(handle, ReadRequest("/x", 0))
            assert info.value.needed == 8
            assert info.value.hint == BUDGET_HINT
        finally:
            held.release()
        assert fetch(reader, handle, ReadRequest("/x", 0)).tolist() == 0.0
    reader.close()


def test_filtered_chunk_bigger_than_its_cache_is_decoded_once(tmp_path: Path) -> None:
    """A filtered chunk larger than the dataset's chunk cache is decoded again for every block
    that reads part of it (measured: 16 blocks of a 32 MiB gzip chunk took 372 ms against
    27 ms with a cache that holds it). Whole-chunk blocks are planned when they fit; otherwise
    the smaller blocks stay and the work counts each decode."""
    side = 1024  # one 8 MiB float64 chunk
    path = tmp_path / "big_chunk.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "x",
            data=np.arange(side * side, dtype="<f8").reshape(side, side),
            chunks=(side, side),
            compression="gzip",
            compression_opts=1,
        )
    chunk = side * side * 8
    budget = MemoryBudget(32 * MiB)  # hdf5_caches holds 4.8 MiB: the chunk bypasses the cache
    reader = Slicer(budget)
    with opened(path, budget) as handle:
        rdcc = handle.rdcc_for("/x")
        assert rdcc is not None
        assert rdcc.nbytes < chunk
        direct = ReadRequest("/x", use_cache=False)  # no block buffer: whole chunks fit
        plan = reader.plan(handle, direct)
        assert plan.blocks is not None
        assert (plan.blocks.n_blocks, plan.blocks.parts_per_chunk) == (1, 1)
        assert plan.cost.read_bytes == chunk
        guard.reset_read_counts()
        with reader.read(handle, direct) as result:
            assert float(result.array[-1, -1]) == side * side - 1
        assert reads() == 1
        cached = ReadRequest("/x")  # a whole-chunk block buffer would not fit: 4 parts
        plan = reader.plan(handle, cached)
        assert plan.blocks is not None
        assert plan.blocks.n_blocks == plan.blocks.parts_per_chunk == 4
        assert plan.cost.read_bytes == 4 * chunk
        assert plan.cost.total_work == plan.cost.output_bytes + 4 * chunk + rdcc.nbytes
    reader.close()

"""pandas_store.h5, generated at the ci profile into a temporary directory.

The test process plays the generator's parent: it must never import pandas or tables.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import pandas_store
from fixturegen.common import PROFILES, FixtureContext

from tests.guard import allow_direct_reads

Generated = tuple[Path, dict[str, Any]]

CI_ROWS = PROFILES["ci"].pandas_rows
WRITER_MODULES = ("pandas", "tables")
VARIANT_ROWS = 1_000
VARIANTS = (
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/empty_fixed",
    "/variants/multicol_fixed",
    "/variants/multirow_fixed",
    "/variants/series_table",
    "/variants/strindex_fixed",
    "/variants/tz_fixed",
)
MINUTE_US = 60_000_000
#: 2024-03-30T23:00:00Z (midnight in Berlin), 2024-03-31T00:00:00 (naive) and
#: 2020-01-01T00:00:00Z in microseconds.
BERLIN_T0_US = int(dt.datetime(2024, 3, 30, 23, tzinfo=dt.UTC).timestamp()) * 1_000_000
NAIVE_T0_US = int(dt.datetime(2024, 3, 31, tzinfo=dt.UTC).timestamp()) * 1_000_000
T0_US = int(dt.datetime(2020, 1, 1, tzinfo=dt.UTC).timestamp()) * 1_000_000


def _generate(out: Path) -> Generated:
    already = {m for m in WRITER_MODULES if m in sys.modules}
    ctx = FixtureContext(out, PROFILES["ci"], verbose=False)
    with allow_direct_reads():  # the generator verifies the file by reading it back
        result = pandas_store.generate(ctx)
    # pandas and tables were imported by the child process only.
    assert {m for m in WRITER_MODULES if m in sys.modules} == already
    assert result.name == "pandas_store"
    assert result.files == ["pandas_store.h5"]
    info = json.loads(json.dumps(result.info))  # what tests later read from the manifest
    assert info == result.info
    return out / "pandas_store.h5", info


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(tmp_path_factory.mktemp("pandas_store"))


def _frame_values(info: dict[str, Any]) -> dict[str, Any]:
    return pandas_store.frame_values(pandas_store.make_spec(info["rows"], info["seed"]))


def _native_values(info: dict[str, Any]) -> dict[str, Any]:
    return pandas_store.native_values(pandas_store.make_spec(info["rows"], info["seed"]))


def test_written_by_pandas_and_pytables_in_a_child(store: Generated) -> None:
    _, info = store
    writer = info["writer"]
    assert writer["h5py_imported"] is False
    for library in ("pandas", "tables", "hdf5"):
        assert isinstance(writer[library], str)
        assert writer[library]
    assert writer["dtypes"] == {
        "id": "int64",
        "value": "float64",
        "flag": "bool",
        "when": "datetime64[ns]",
        "label": "str",
        "obj": "object",
    }
    # pandas warns that it pickles the mixed object column.
    assert any("pickle" in w and "obj" in w for w in writer["warnings"])
    assert not any("track_times" in w for w in writer["warnings"])
    assert info["rows"] == CI_ROWS
    assert info["byte_identical_across_runs"] is False


def test_pandas_keys_as_recorded(store: Generated) -> None:
    path, info = store
    keys = info["keys"]
    assert list(keys) == ["/fixed", "/table", "/series", "/multi"]
    assert set(keys) <= set(info["writer"]["keys"])
    with h5py.File(path, "r") as f:
        assert list(f) == ["fixed", "multi", "native", "series", "table", "variants"]
        assert f.attrs["PYTABLES_FORMAT_VERSION"].decode() == info["pytables_format_version"]
        for key, entry in keys.items():
            assert f[key].attrs["pandas_type"].decode() == entry["pandas_type"], key
            assert entry["meaning"]
        assert f["/table"].attrs["table_type"] == b"appendable_frame"
        assert f["/multi"].attrs["axis0_variety"] == b"multi"
        typed = []
        f.visititems(
            lambda n, o: (
                typed.append("/" + n)
                if isinstance(o, h5py.Group) and "pandas_type" in o.attrs
                else None
            )
        )
    assert sorted(typed) == sorted(info["pandas_groups"])
    assert set(keys) | set(info["variants"]) | {pandas_store.CATEGORY_META_KEY} == set(typed)
    assert keys["/table"]["complib"] == "blosc2:zstd"
    assert keys["/table"]["filter_id"] == 32026


def test_every_object_is_listed_with_its_type_and_meaning(store: Generated) -> None:
    path, info = store
    objects = info["objects"]
    found: dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        found["/"] = f
        f.visititems(lambda n, o: found.__setitem__("/" + n, o))
        assert set(found) == set(objects)
        for name, obj in found.items():
            entry = objects[name]
            assert entry["meaning"], name
            if isinstance(obj, h5py.Dataset):
                assert entry["kind"] == "dataset"
                assert entry["hdf5_type"] == pandas_store.describe_type(obj.id.get_type())
                assert entry["shape"] == list(obj.shape)
            else:
                assert entry["kind"] == "group"
            if "CLASS" in obj.attrs:
                assert entry["class"] == obj.attrs["CLASS"].decode(), name
    for name in ("/native/table", "/native/earray", "/native/carray", "/native/vlarray"):
        assert info["native"][name] == objects[name]["meaning"]
    assert objects["/table/table"]["filters"] == [32026]
    assert objects["/native/carray"]["filters"] == [2, 1]
    assert objects["/native/earray"]["maxshape"] == [None, 3]
    assert "never unpickle" in objects["/fixed/block4_values"]["meaning"]


def test_native_table_hdf5_types(store: Generated) -> None:
    path, info = store
    members = info["native_table"]["members"]
    assert members == {
        "id": "int64",
        "energy": "float32",
        "name": "string[16] (ascii, nullterm)",
        "flag": "bitfield8",
        "when": "time (8 bytes)",
        "color": "enum uint8 {red=0, green=1, blue=2}",
        "vec": "float32[3]",
        "pos": "compound {x: float64, y: float64}",
    }
    with h5py.File(path, "r") as f:
        dset = f["/native/table"]
        tid = dset.id.get_type()
        classes = {
            tid.get_member_name(i).decode(): tid.get_member_type(i).get_class()
            for i in range(tid.get_nmembers())
        }
        when = tid.get_member_type(tid.get_member_index(b"when"))
        assert when.equal(h5py.h5t.UNIX_D64LE)
        with pytest.raises(TypeError) as excinfo:
            _ = dset.dtype
        assert int(dset.attrs["NROWS"]) == CI_ROWS
        assert list(f["/native/_i_table"]) == ["id"]
    assert f"TypeError: {excinfo.value}" == info["hdf5_types"]["time64"]["h5py_dtype_error"]
    assert classes == {
        "id": h5py.h5t.INTEGER,
        "energy": h5py.h5t.FLOAT,
        "name": h5py.h5t.STRING,
        "flag": h5py.h5t.BITFIELD,
        "when": h5py.h5t.TIME,
        "color": h5py.h5t.ENUM,
        "vec": h5py.h5t.ARRAY,
        "pos": h5py.h5t.COMPOUND,
    }


def test_recorded_hdf5_types_match_the_file(store: Generated) -> None:
    path, info = store
    types = info["hdf5_types"]
    assert set(types) >= {"bool", "time64", "enum", "strings", "pickled_blocks"}
    assert types["bool"]["/native/table:flag"] == "bitfield8"
    assert types["bool"]["/table/table:flag"] == "bitfield8"
    assert types["time64"]["hdf5"] == "time (8 bytes)"
    assert types["time64"]["encoding"] == "little-endian int64: seconds << 32 | microseconds"
    assert types["enum"]["hdf5"] == "enum uint8 {red=0, green=1, blue=2}"
    assert types["datetime64"]["value_type"] == "datetime64[ns]"
    assert types["vlunicode"]["hdf5"] == "vlen uint32[]"
    with h5py.File(path, "r") as f:
        table_type = f["/table/table"].id.get_type()
        label = table_type.get_member_type(table_type.get_member_index(b"label"))
        assert pandas_store.describe_type(label) == types["strings"]["/table/table:label"]
        assert label.get_size() == len(f"row {CI_ROWS - 1}")  # pandas sizes it to the longest
        bool_path = next(k for k in types["bool"] if k.startswith("/fixed/"))
        bool_type = f[bool_path].id.get_type()
        assert bool_type.get_class() == h5py.h5t.BITFIELD
        assert f[bool_path].dtype == np.dtype("u1")  # h5py maps bitfields to unsigned ints
        when_block = f[types["datetime64"]["path"]]
        assert when_block.attrs["value_type"] == b"datetime64[ns]"
        assert when_block.dtype == np.dtype("<i8")


def test_pickled_blocks_are_recorded_and_never_unpickled(store: Generated) -> None:
    path, info = store
    blocks = info["hdf5_types"]["pickled_blocks"]
    assert sorted(c for b in blocks for c in b["columns"]) == ["label", "obj"]
    with h5py.File(path, "r") as f:
        for block in blocks:
            dset = f[block["path"]]
            assert dset.attrs["CLASS"] == b"VLARRAY"
            assert dset.attrs["PSEUDOATOM"] == b"object"
            assert dset.shape == (1,)
            assert h5py.check_vlen_dtype(dset.dtype) == np.dtype("u1")
            assert pandas_store.describe_type(dset.id.get_type()) == "vlen uint8[]"
            with allow_direct_reads():
                raw = bytes(dset[0])  # the pickle's bytes; never passed to pickle
            assert raw[:2] == bytes([0x80, block["pickle_protocol"]])
            assert raw.endswith(b".")
            assert len(raw) == block["pickle_bytes"]
        label = next(b for b in blocks if b["columns"] == ["label"])
        assert label["attrs"]["value_type"] == "str"
        attrs = f["/table"].attrs
        for name in info["hdf5_types"]["pickled_attributes"]["/table"]:
            value = attrs[name]
            assert isinstance(value, bytes), name
            assert value.startswith(b"(")  # protocol-0 pickle text
            assert value.endswith(b".")


def test_table_format_values_and_filter(store: Generated) -> None:
    path, info = store
    values = _frame_values(info)
    table = info["table"]
    assert table["columns"] == ["index", "id", "value", "flag", "when", "label"]
    assert table["filters"][0]["id"] == 32026
    assert table["filters"][0]["cd_values"][4:] == [5, 1, 5]  # level 5, shuffle, zstd
    assert table["indexed_columns"] == sorted(["index", "id", "value", "flag", "when", "label"])
    with h5py.File(path, "r") as f, allow_direct_reads():
        data = f["/table/table"][...]  # Blosc2: hdf5plugin is imported by pandas_store
    np.testing.assert_array_equal(data["index"], np.arange(CI_ROWS))
    np.testing.assert_array_equal(data["value"], values["value"])
    np.testing.assert_array_equal(data["flag"], (np.arange(CI_ROWS) % 3 == 0).astype(np.uint8))
    np.testing.assert_array_equal(data["when"], values["when_ns"])
    assert data["label"][7] == b"row 7"
    assert values["when_ns"][0] == 1_577_836_800 * 10**9  # 2020-01-01T00:00:00Z


def test_fixed_series_and_multi_values(store: Generated) -> None:
    path, info = store
    values = _frame_values(info)
    blocks = info["fixed_blocks"]
    by_column = {c: p for p, b in blocks.items() for c in b["columns"]}
    with h5py.File(path, "r") as f, allow_direct_reads():
        ids = f[by_column["id"]][:, 0]
        flags = f[by_column["flag"]][:, 0]
        series = f["/series/values"][...]
        multi = f["/multi/block0_values"][...]
        levels = [f[f"/multi/axis0_level{k}"][...].tolist() for k in range(2)]
        codes = [f[f"/multi/axis0_label{k}"][...].tolist() for k in range(2)]
    np.testing.assert_array_equal(ids, np.arange(CI_ROWS))
    np.testing.assert_array_equal(flags, (np.arange(CI_ROWS) % 3 == 0).astype(np.uint8))
    np.testing.assert_array_equal(series, np.arange(CI_ROWS) * 0.5)
    np.testing.assert_array_equal(series, values["series"])
    np.testing.assert_array_equal(multi, np.arange(CI_ROWS)[:, None] * 10.0 + np.arange(4))
    np.testing.assert_array_equal(multi, values["multi"])
    assert levels == [[b"a", b"b"], [b"x", b"y"]]
    assert codes == [[0, 0, 1, 1], [0, 1, 0, 1]]
    assert info["keys"]["/multi"]["columns"] == [["a", "x"], ["a", "y"], ["b", "x"], ["b", "y"]]


def test_native_values_follow_the_formulas(store: Generated) -> None:
    path, info = store
    values = _native_values(info)
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/native/table"]
        tid = dset.id.get_type()
        records = np.empty(dset.shape, dtype=pandas_store.raw_dtype(tid))
        dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, records, mtype=tid)
        earray = f["/native/earray"][...]
        carray = f["/native/carray"][...]
        vlarray = list(f["/native/vlarray"][...])
        codes = list(f["/native/vlunicode"][...])
    when = records["when"].astype(np.int64)
    row = np.arange(CI_ROWS)
    np.testing.assert_array_equal(records["id"], row)
    np.testing.assert_array_equal(when >> 32, 1_500_000_000 + row)
    np.testing.assert_array_equal(when & 0xFFFFFFFF, (row % 4) * 250_000)
    np.testing.assert_array_equal(records["color"], row % 3)
    np.testing.assert_array_equal(records["flag"], (row % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(records["vec"][5], [5.0, 6.0, 7.0])
    np.testing.assert_array_equal(records["pos"]["y"], -row * 0.25)
    assert records["name"][12] == b"particle 000012"
    np.testing.assert_array_equal(records["name"], values["name"])
    np.testing.assert_array_equal(records["energy"], values["energy"])
    np.testing.assert_array_equal(earray, values["earray"])
    assert carray.dtype == np.dtype("<i2")
    assert carray.shape == (256, 256)
    assert int(carray[1, 2]) == 258
    assert len(vlarray) == 100
    assert vlarray[0].size == 0
    np.testing.assert_array_equal(vlarray[9], np.arange(2, dtype=np.int32) + 9)
    assert ["".join(map(chr, c)) for c in codes] == info["vlunicode"]
    assert info["vlunicode"] == ["alpha", "Grüße", "日本語", "", "emoji 🚀"]


def test_child_program_imports_no_h5py() -> None:
    program = pandas_store.child_program()
    tree = ast.parse(program)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "json", "sys", "warnings", "numpy", "pandas", "tables"}
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert defined == {
        "frame_values",
        "native_values",
        "variant_values",
        "variant_objects",
        "write_store",
    }


def test_child_failures_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "x.h5"
    monkeypatch.setattr(pandas_store, "child_program", lambda: "import sys\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match="exit status 3"):
        pandas_store.run_child(target, {})
    monkeypatch.setattr(
        pandas_store, "child_program", lambda: "raise ModuleNotFoundError('tables')\n"
    )
    with pytest.raises(RuntimeError, match="fixtures' dependency group"):
        pandas_store.run_child(target, {})
    monkeypatch.setattr(pandas_store, "child_program", lambda: "print('  ')\n")
    with pytest.raises(RuntimeError, match="printed no report"):
        pandas_store.run_child(target, {})
    monkeypatch.setattr(pandas_store, "child_program", lambda: "print('noise')\nprint('[1]')\n")
    assert pandas_store.run_child(target, {}) == [1]  # the report is the last line


@pytest.mark.parametrize("rows", [0, -5, 10**7 + 1])
def test_rejects_bad_row_counts(tmp_path: Path, rows: int) -> None:
    profile = dataclasses.replace(PROFILES["ci"], pandas_rows=rows)
    with pytest.raises(ValueError, match="rows must be in"):
        pandas_store.generate(FixtureContext(tmp_path, profile, verbose=False))
    assert list(tmp_path.iterdir()) == []


def test_a_single_row(tmp_path: Path) -> None:
    profile = dataclasses.replace(PROFILES["ci"], pandas_rows=1)
    with allow_direct_reads():
        result = pandas_store.generate(FixtureContext(tmp_path, profile, verbose=False))
    info = result.info
    assert info["rows"] == 1
    assert info["hdf5_types"]["strings"]["/table/table:label"] == "string[5] (ascii, nullterm)"
    with h5py.File(tmp_path / "pandas_store.h5", "r") as f:
        assert f["/native/table"].shape == (1,)
        assert f["/native/earray"].shape == (1, 3)
        assert f["/fixed/axis1"].shape == (1,)
        assert int(f["/table/table"].attrs["NROWS"]) == 1
        # the variants keep their own row count at every profile
        assert f["/variants/tz_fixed/axis1"].shape == (VARIANT_ROWS,)
        assert int(f["/variants/blocks_table/table"].attrs["NROWS"]) == VARIANT_ROWS
    assert info["variants"]["/variants/series_table"]["rows"] == VARIANT_ROWS


def test_table_chunks_do_not_follow_the_cpu_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyTables sizes a blosc2 table's chunks by the L3 cache that py-cpuinfo reports (read
    from its cache file in the home folder first); a CI runner reporting about 480 MiB wrote
    /table/table as one 480 MiB chunk. The child ignores CPU facts: 1 MiB chunks here, as on
    a host that reports none."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".pytables-cpuinfo.json").write_text(
        json.dumps({"l3_cache_size": 480 * 1024 * 1024, "l2_cache_size": 2 * 1024 * 1024})
    )
    monkeypatch.setenv("HOME", str(home))  # Path.home() in the child (USERPROFILE on Windows)
    monkeypatch.setenv("USERPROFILE", str(home))
    out = tmp_path / "out"
    out.mkdir()
    profile = dataclasses.replace(PROFILES["ci"], pandas_rows=1)
    with allow_direct_reads():
        pandas_store.generate(FixtureContext(out, profile, verbose=False))
    with h5py.File(out / "pandas_store.h5", "r") as f:
        dset = f["/table/table"]
        assert dset.chunks == ((1024 * 1024) // dset.dtype.itemsize,)  # 25,575 rows of 41 bytes


def test_content_is_deterministic(tmp_path: Path, store: Generated) -> None:
    _, info = store
    _, again = _generate(tmp_path)
    assert again == info


def test_describe_and_raw_dtype_helpers() -> None:
    be = h5py.h5t.py_create(np.dtype(">i4"))
    assert pandas_store.describe_type(be) == "int32 (big-endian)"
    assert pandas_store.raw_dtype(be) == np.dtype(">i4")
    vlen = h5py.h5t.py_create(h5py.string_dtype("utf-8"), logical=True)
    assert pandas_store.describe_type(vlen) == "string (vlen, utf-8)"
    with pytest.raises(ValueError, match="no raw layout"):
        pandas_store.raw_dtype(vlen)
    compound = h5py.h5t.py_create(np.dtype([("a", "<u2"), ("b", "<f8", (2, 3))]))
    assert pandas_store.describe_type(compound) == "compound {a: uint16, b: float64[2×3]}"
    assert pandas_store.raw_dtype(compound) == np.dtype(
        {
            "names": ["a", "b"],
            "formats": ["<u2", ("<f8", (2, 3))],
            "offsets": [0, 2],
            "itemsize": 50,
        }
    )
    assert pandas_store.describe_type(h5py.h5t.UNIX_D32LE) == "time (4 bytes)"
    assert pandas_store.raw_dtype(h5py.h5t.UNIX_D64BE) == np.dtype(">i8")


# --- /variants (Milestone 5b, contract 8.1.1) --------------------------------------------------


def _row() -> np.ndarray[Any, Any]:
    return np.arange(VARIANT_ROWS, dtype=np.int64)


def _p0_list(names: list[str]) -> bytes:
    """The protocol-0 text PyTables writes for a list of str, spelled out by hand."""
    body = b"".join(f"V{n}\np{i + 1}\na".encode() for i, n in enumerate(names))
    return b"(lp0\n" + body + b"."


def _multi_labels(group: h5py.Group, prefix: str) -> list[tuple[str, ...]]:
    count = int(group.attrs[f"{prefix}_nlevels"])
    levels = [
        [v.decode() if isinstance(v, bytes) else str(v) for v in group[f"{prefix}_level{k}"][...]]
        for k in range(count)
    ]
    codes = [group[f"{prefix}_label{k}"][...] for k in range(count)]
    return [tuple(levels[k][int(c[i])] for k, c in enumerate(codes)) for i in range(len(codes[0]))]


def test_the_variants_are_written_by_the_same_child(store: Generated) -> None:
    _, info = store
    writer = info["writer"]["variants"]
    assert sorted(f"/variants/{name}" for name in writer) == list(VARIANTS)
    assert writer["tz_fixed"]["dtypes"] == {
        "a": "int64",
        "b": "float64",
        "b2": "float64",
        "c": "float32",
        "t_utc": "datetime64[us, UTC]",
        "t_naive": "datetime64[us]",
        "d": "timedelta64[us]",
    }
    assert writer["tz_fixed"]["index"] == "datetime64[us, Europe/Berlin]"
    assert writer["blocks_table"]["index"] == "datetime64[us]"
    assert writer["blocks_table"]["dtypes"]["s"] == "str"
    assert writer["cat_table"]["dtypes"] == {"a": "int64", "cat": "category"}
    assert writer["strindex_fixed"]["index"] == "str"
    assert writer["series_table"]["type"] == "Series"
    assert writer["multirow_fixed"]["index_names"] == ["key", "n"]
    assert writer["empty_fixed"]["shape"] == [0, 2]
    assert sorted(info["variants"]) == list(VARIANTS)
    for key in VARIANTS:
        assert info["variants"][key]["meaning"] == info["objects"][key]["meaning"]


def test_every_pandas_group_is_recorded_the_categories_table_too(store: Generated) -> None:
    path, info = store
    with h5py.File(path, "r") as f:
        found: dict[str, str] = {}
        f.visititems(
            lambda n, o: (
                found.__setitem__("/" + n, o.attrs["pandas_type"].decode())
                if isinstance(o, h5py.Group) and "pandas_type" in o.attrs
                else None
            )
        )
    assert found == info["pandas_groups"]
    assert found["/variants/cat_table/meta/cat/meta"] == "series_table"
    assert {k: found[k] for k in VARIANTS} == {
        "/variants/blocks_table": "frame_table",
        "/variants/cat_table": "frame_table",
        "/variants/empty_fixed": "frame",
        "/variants/multicol_fixed": "frame",
        "/variants/multirow_fixed": "frame",
        "/variants/series_table": "series_table",
        "/variants/strindex_fixed": "frame",
        "/variants/tz_fixed": "frame",
    }
    assert len(found) == 4 + len(VARIANTS) + 1


def test_tz_fixed_blocks_zones_and_values(store: Generated) -> None:
    path, info = store
    row = _row()
    with h5py.File(path, "r") as f, allow_direct_reads():
        g = f["/variants/tz_fixed"]
        assert int(g.attrs["nblocks"]) == 6
        assert [v.decode() for v in g["axis0"][...]] == list(pandas_store.TZ_FIXED_COLUMNS)
        items = [[v.decode() for v in g[f"block{k}_items"][...]] for k in range(6)]
        assert items == [["a"], ["b", "b2"], ["c"], ["t_utc"], ["t_naive"], ["d"]]
        assert g["block1_values"].shape == (VARIANT_ROWS, 2)
        shared = g["block1_values"][...]
        np.testing.assert_array_equal(shared[:, 0], row * 0.5)
        np.testing.assert_array_equal(shared[:, 1], row * -0.25)
        np.testing.assert_array_equal(g["block0_values"][:, 0], row)
        assert g["block2_values"].dtype == np.dtype("<f4")
        np.testing.assert_array_equal(g["block2_values"][:, 0], (row / 8).astype(np.float32))
        for k in (3, 4):
            np.testing.assert_array_equal(g[f"block{k}_values"][:, 0], T0_US + row * MINUTE_US)
            assert g[f"block{k}_values"].attrs["value_type"] == b"datetime64[us]"
        np.testing.assert_array_equal(g["block5_values"][:, 0], row * 1_000_000)
        assert g["block5_values"].attrs["value_type"] == b"timedelta64[us]"
        # the column's zone is a pickle (a GLOBAL), the index's plain text
        assert g["block3_values"].attrs["tz"].startswith(b"cdatetime\ntimezone\n")
        assert "tz" not in g["block4_values"].attrs
        axis1 = g["axis1"]
        assert axis1.attrs["tz"] == b"Europe/Berlin"
        assert axis1.attrs["kind"] == b"datetime64[us]"
        assert axis1.attrs["freq"].startswith(b"cpandas._libs.tslibs.offsets\nMinute\n")
        index = axis1[...]
    np.testing.assert_array_equal(index, BERLIN_T0_US + row * MINUTE_US)
    # row 120 is 01:00 UTC, when Berlin moves from 02:00 CET to 03:00 CEST
    switch = int(dt.datetime(2024, 3, 31, 1, tzinfo=dt.UTC).timestamp()) * 1_000_000
    assert int(index[pandas_store.DST_ROW]) == switch
    record = info["variants"]["/variants/tz_fixed"]
    assert record["shared_block"] == "/variants/tz_fixed/block1_values"
    assert record["index"]["tz"] == "Europe/Berlin"
    assert record["blocks"][3]["tz"]["opcodes"] == "(.IRcpt"
    assert record["index"]["freq"]["pickle"].startswith("cpandas.")


def test_blocks_table_values_blocks(store: Generated) -> None:
    path, info = store
    row = _row()
    with h5py.File(path, "r") as f, allow_direct_reads():
        g = f["/variants/blocks_table"]
        dset = g["table"]
        assert dset.dtype.names == ("index", *(f"values_block_{k}" for k in range(6)))
        assert dset.dtype["values_block_1"] == np.dtype(("<f8", (2,)))
        assert dset.attrs["values_block_1_kind"] == _p0_list(["b", "b2"])
        assert dset.attrs["values_block_0_kind"] == _p0_list(["a"])
        assert dset.attrs["values_block_5_kind"] == _p0_list(["s"])
        assert dset.attrs["values_block_5_meta"] == b"str"
        assert dset.attrs["values_block_3_dtype"] == b"datetime64[us]"
        assert dset.attrs["values_block_4_dtype"] == b"timedelta64[us]"
        assert dset.attrs["index_kind"] == b"datetime64[us]"
        assert g.attrs["data_columns"] == b"(lp0\n."
        assert g.attrs["index_cols"] == b"(lp0\n(I0\nVindex\np1\ntp2\na."
        assert b"\nc" in g.attrs["info"]  # the index frequency: a GLOBAL
        assert "_i_table" not in g  # no PyTables index was asked for
        data = dset[...]
    np.testing.assert_array_equal(data["index"], NAIVE_T0_US + row * MINUTE_US)
    np.testing.assert_array_equal(data["values_block_0"][:, 0], row)
    np.testing.assert_array_equal(data["values_block_1"][:, 0], row * 0.5)
    np.testing.assert_array_equal(data["values_block_1"][:, 1], row * -0.25)
    np.testing.assert_array_equal(data["values_block_3"][:, 0], T0_US + row * MINUTE_US)
    assert data["values_block_5"][7, 0] == b"s7"
    blocks = info["variants"]["/variants/blocks_table"]["values_blocks"]
    assert blocks["values_block_1"]["columns"] == ["b", "b2"]
    assert [b["columns"] for b in blocks.values()] == [
        list(c) for c in pandas_store.BLOCKS_TABLE_BLOCKS
    ]


def test_cat_table_and_its_categories(store: Generated) -> None:
    path, info = store
    row = _row()
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/variants/cat_table/table"]
        assert dset.dtype.names == ("index", "a", "cat")
        assert dset.dtype["cat"] == np.dtype("i1")
        assert dset.attrs["cat_meta"] == b"category"
        assert dset.attrs["a_meta"] == b"N."
        assert f["/variants/cat_table"].attrs["data_columns"] == _p0_list(["a", "cat"])
        data = dset[...]
        meta = f["/variants/cat_table/meta/cat/meta"]
        assert meta.attrs["pandas_type"] == b"series_table"
        labels = meta["table"][...]
        assert "_i_table" in meta  # pandas indexes the categories table whatever put() asked
    np.testing.assert_array_equal(data["a"], row)
    np.testing.assert_array_equal(data["cat"], row % 3)
    assert labels["values"].tolist() == [b"low", b"mid", b"high"]
    categorical = info["variants"]["/variants/cat_table"]["categorical"]
    assert categorical["categories"] == ["low", "mid", "high"]
    assert categorical["labels"] == "/variants/cat_table/meta/cat/meta/table"


def test_string_index_series_table_and_multirow(store: Generated) -> None:
    path, info = store
    row = _row()
    with h5py.File(path, "r") as f, allow_direct_reads():
        s = f["/variants/strindex_fixed"]
        labels = s["axis1"][...].tolist()
        assert s["axis1"].attrs["name"] == b"key"
        assert s["axis1"].attrs["kind"] == b"string"
        np.testing.assert_array_equal(s["block0_values"][:, 0], row * 1.5)
        series = f["/variants/series_table/table"]
        assert series.dtype.names == ("index", "x")
        values = series[...]
        m = f["/variants/multirow_fixed"]
        assert m.attrs["axis1_variety"] == b"multi"
        index = _multi_labels(m, "axis1")
        names = [m[f"axis1_level{k}"].attrs["name"] for k in range(2)]
        assert [v.decode() for v in m["axis0"][...]] == ["v", "w"]
    assert labels[0] == b"k0000"
    assert labels[1] == "Grüße".encode()
    assert labels[-1] == b"k0999"
    np.testing.assert_array_equal(values["x"], row * 0.25)
    np.testing.assert_array_equal(values["index"], row)
    assert names == [b"key", b"n"]
    assert index[:3] == [("p", "0"), ("q", "0"), ("p", "1")]
    assert index[-1] == ("q", str((VARIANT_ROWS - 1) // 2))
    assert info["variants"]["/variants/strindex_fixed"]["index"]["name"] == "key"


def test_multicol_fixed_block_order_differs_from_axis0(store: Generated) -> None:
    path, info = store
    row = _row()
    with h5py.File(path, "r") as f, allow_direct_reads():
        g = f["/variants/multicol_fixed"]
        assert g.attrs["axis0_variety"] == b"multi"
        axis0 = _multi_labels(g, "axis0")
        blocks = [_multi_labels(g, f"block{k}_items") for k in range(int(g.attrs["nblocks"]))]
        values = [g[f"block{k}_values"][...] for k in range(len(blocks))]
    assert axis0 == [("a", "x"), ("a", "y"), ("b", "x"), ("b", "y")]
    order = [label for block in blocks for label in block]
    assert sorted(order) == sorted(axis0)
    assert order != axis0  # a plan must map columns by their level tuples
    expected: dict[tuple[str, ...], np.ndarray[Any, Any]] = {
        ("a", "x"): row * 1.0,
        ("a", "y"): row * 10,
        ("b", "x"): row * 2.0,
        ("b", "y"): row * 20,
    }
    for block, data in zip(blocks, values, strict=True):
        for j, label in enumerate(block):
            np.testing.assert_array_equal(data[:, j], expected[label])
    record = info["variants"]["/variants/multicol_fixed"]
    assert record["block_order_differs"] is True
    assert [tuple(c) for c in record["block_order"]] == order
    assert record["level_names"] == ["upper", "lower"]


def test_empty_fixed_placeholders_are_recorded(store: Generated) -> None:
    path, info = store
    record = info["variants"]["/variants/empty_fixed"]
    assert record["rows"] == 0
    assert record["columns"] == ["i", "f"]
    placeholders = record["placeholders"]
    assert sorted(placeholders) == [
        "/variants/empty_fixed/axis1",
        "/variants/empty_fixed/block0_values",
        "/variants/empty_fixed/block1_values",
    ]
    with h5py.File(path, "r") as f:
        for name, entry in placeholders.items():
            dset = f[name]
            assert list(dset.shape) == entry["stored_shape"]
            assert dset.attrs["shape"] == entry["shape_attr"].encode("ascii")
            assert int(dset.attrs["transposed"]) == entry["transposed"] == 0
            assert dset.attrs["value_type"].decode() == entry["value_type"]
        assert f["/variants/empty_fixed/axis1"].attrs["shape"] == b"(I0\ntp0\n."
        for k in (0, 1):
            assert f[f"/variants/empty_fixed/block{k}_values"].attrs["shape"] == b"(I1\nI0\ntp0\n."
    assert [p["stands_for"] for p in placeholders.values()] == [[0], [1, 0], [1, 0]]
    assert {p.get("column"): p["value_type"] for p in placeholders.values()} == {
        None: "int64",
        "i": "int64",
        "f": "float64",
    }


def test_protocol0_attributes_are_catalogued(store: Generated) -> None:
    path, info = store
    catalogue = info["protocol0_attributes"]
    refused = sorted(k for k, v in catalogue.items() if not v["literal"])
    assert refused == [
        "/variants/blocks_table@info",
        "/variants/tz_fixed/axis1@freq",
        "/variants/tz_fixed/block3_values@tz",
    ]
    assert "/table@info" in catalogue
    assert catalogue["/table@info"]["literal"] is True
    assert catalogue["/variants/empty_fixed/axis1@shape"]["opcodes"] == "(.Ipt"
    with h5py.File(path, "r") as f:
        for key, entry in catalogue.items():
            obj_path, name = key.rsplit("@", 1)
            raw = bytes(f[obj_path].attrs[name])
            assert raw.endswith(b".")
            assert len(raw) == entry["bytes"]
            assert pandas_store.p0_opcodes(raw) == entry["opcodes"]
            assert raw != b"N."


def test_p0_helpers() -> None:
    assert pandas_store.p0((1, 0)) == b"(I1\nI0\ntp0\n."
    assert pandas_store.p0(["b", "b2"]) == _p0_list(["b", "b2"])
    assert pandas_store.p0_opcodes(b"(lp0\nVb\np1\na.") == "(.Valp"
    assert pandas_store.p0_opcodes(b"N.") == ".N"
    assert pandas_store.p0_opcodes(b"cdatetime\ntimezone\n.") == ".c"
    for not_a_pickle in (b"", b"string", b"category", b"datetime64[us]", b"(lp0\nVb", b"N.x"):
        assert pandas_store.p0_opcodes(not_a_pickle) is None, not_a_pickle
    assert pandas_store.p0_opcodes(b"\x80\x04K\x01.") is None  # protocol 4: binary opcodes
    assert pandas_store.p0_opcodes(b"(I1\n") is None  # no STOP


def test_the_variants_add_less_than_one_megabyte(store: Generated, tmp_path: Path) -> None:
    path, _ = store
    copy = tmp_path / "variants.h5"
    with h5py.File(path, "r") as src, h5py.File(copy, "w") as dst:
        src.copy(src["/variants"], dst, "variants")
    assert copy.stat().st_size <= 1 << 20, copy.stat().st_size

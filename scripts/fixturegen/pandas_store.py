"""``pandas_store.h5``: what pandas' HDFStore and PyTables write, checked with h5py only.

A CHILD process writes the file and is the only process that imports pandas and tables:
PyTables bundles its own HDF5 (1.14), which must not share a process with h5py's HDF5 2.0.
The child runs the source of :func:`frame_values`, :func:`native_values` and
:func:`write_store` (taken with ``inspect.getsource``) under ``python -I -``, so it imports
NumPy, pandas and tables only, never h5py or the rest of ``fixturegen``. The parent never
imports pandas or tables; it verifies the file with h5py and records what it finds. With
``profile.pandas_rows`` = N:

HDFStore keys (pandas)
    ``/fixed``: DataFrame in the fixed format with columns ``id`` int64, ``value`` float64
    (seeded normal), ``flag`` bool, ``when`` datetime64[ns], ``label`` str and ``obj`` (object:
    ints, strings and None). pandas stores each dtype block separately; the str and object
    blocks become one-element VLARRAYs of pickled Python objects (vlen uint8 with attribute
    ``PSEUDOATOM = "object"``) that a viewer must never unpickle.
    ``/table``: the same frame without ``obj`` in the table format, ``data_columns=True``,
    ``complib="blosc2:zstd"`` level 5 (HDF5 filter 32026); pandas also indexes every data
    column under ``/table/_i_table`` and keeps protocol-0 pickles in string attributes.
    ``/series``: Series in the fixed format. ``/multi``: DataFrame with two-level MultiIndex
    columns in the fixed format.
PyTables objects (``/native``)
    ``table``: Table with Int64, Float32, String(16), Bool (an HDF5 bitfield), Time64 (the HDF5
    TIME class, which h5py cannot map to NumPy), Enum (uint8), shaped Float32 (3,) and nested
    columns, indexed on ``id``. ``earray``: EArray float64 (N, 3), extendable along axis 0.
    ``carray``: CArray int16 (256, 256), zlib 4 + shuffle. ``vlarray``: VLArray of int32 rows
    ``arange(k % 7) + k`` (row 0 is empty). ``vlunicode``: VLArray of strings stored as vlen
    uint32 code points (``PSEUDOATOM = "vlunicode"``).

``info`` lists every object with its HDF5 type and meaning, the HDF5 types PyTables produced
(bool, Time64, enum, strings, the pickled blocks) and the formulas of every value. Content is
deterministic for a seed, but the bytes differ between runs: pandas 3.1 passes ``track_times``
only to the node of a table-format key, and PyTables indexes always record modification times.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.pandas_store --out DIR``.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import h5py
import hdf5plugin  # registering Blosc2 lets the parent read /table/table back
import numpy as np

from fixturegen.common import FixtureContext, FixtureResult, atomic_output, main_for

NAME: Final = "pandas_store"
FILENAME: Final = "pandas_store.h5"
#: pandas keys, in name order.
PANDAS_KEYS: Final = ("/fixed", "/multi", "/series", "/table")
FRAME_COLUMNS: Final = ("id", "value", "flag", "when", "label", "obj")
TABLE_COLUMNS: Final = ("id", "value", "flag", "when", "label")
MULTI_COLUMNS: Final = (("a", "x"), ("a", "y"), ("b", "x"), ("b", "y"))
MULTI_NAMES: Final = ("upper", "lower")
#: 2020-01-01T00:00:00Z in nanoseconds: ``when`` = T0_NS + row seconds.
T0_NS: Final = 1_577_836_800_000_000_000
#: Seconds since the epoch of row 0 of /native/table's Time64 column ``when``.
NATIVE_T0: Final = 1_500_000_000
COLORS: Final = ("red", "green", "blue")
COMPLIB: Final = "blosc2:zstd"
COMPLEVEL: Final = 5
BLOSC2_FILTER_ID: Final = int(hdf5plugin.Blosc2.filter_id)  # 32026
CARRAY_SHAPE: Final = (256, 256)
VLARRAY_ROWS: Final = 100
VLUNICODE: Final = ("alpha", "Grüße", "日本語", "", "emoji 🚀")
#: ``f"particle {row:06d}"`` fills the 16-byte ``name`` column at 10**7 rows. The child peaks
#: at 736 MB with 10**6 rows (the full profile, 7 s) and 95 MB with 10**4 (ci).
MAX_ROWS: Final = 10**7
#: Generous: the full profile (10**6 rows) takes well under a minute.
CHILD_TIMEOUT: Final = 1800.0

FORMULAS: Final = {
    "id": "row",
    "value": "standard normal from numpy.random.default_rng(seed) (seed in info)",
    "flag": "row % 3 == 0",
    "when": "t0_ns + row * 10**9 (datetime64[ns])",
    "label": "f'row {row}'",
    "obj": "row if row % 3 == 0 else f'item {row}' if row % 3 == 1 else None",
    "series": "row * 0.5",
    "multi": "row * 10.0 + column index (columns a/x, a/y, b/x, b/y)",
    "native.id": "row",
    "native.energy": "row / 4 (float32)",
    "native.name": "f'particle {row:06d}'",
    "native.flag": "row % 2 == 0",
    "native.when": "native_t0 + row + (row % 4) / 4 seconds",
    "native.color": "colors[row % 3]",
    "native.vec": "[row, row + 1, row + 2] (float32)",
    "native.pos": "x = row * 0.25, y = -row * 0.25",
    "earray": "arange(3 * rows).reshape(rows, 3) (float64)",
    "carray": "(256 * i + j) % 1000 (int16)",
    "vlarray": "row k = arange(k % 7) + k (int32)",
    "vlunicode": "the strings in info['vlunicode']",
}

_STRPAD: Final = {
    h5py.h5t.STR_NULLTERM: "nullterm",
    h5py.h5t.STR_NULLPAD: "nullpad",
    h5py.h5t.STR_SPACEPAD: "spacepad",
}


# --- shared by the child (which writes) and the parent (which checks) -------------------------
# These functions run in the child from their source text: they may use only their arguments,
# builtins and what they import themselves (never module globals). They return NumPy arrays
# only, so the parent can check a million rows without a million Python objects.


def frame_values(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The values of the pandas keys (all but the ``obj`` column, which only the child makes)."""
    import numpy as np

    rows = int(spec["rows"])
    row = np.arange(rows, dtype=np.int64)
    digits = len(str(max(rows - 1, 0)))
    return {
        "id": row,
        "value": np.random.default_rng(int(spec["seed"])).standard_normal(rows),
        "flag": row % 3 == 0,
        "when_ns": int(spec["t0_ns"]) + row * 1_000_000_000,
        "label": np.strings.add("row ", row.astype(f"U{digits}")),
        "series": row * 0.5,
        "multi": row[:, None] * 10.0 + np.arange(4),
    }


def native_values(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The values of the PyTables objects under ``/native``."""
    import numpy as np

    rows = int(spec["rows"])
    row = np.arange(rows, dtype=np.int64)
    digits = len(str(max(rows - 1, 0)))
    side = int(spec["carray_shape"][1])
    cells = int(spec["carray_shape"][0]) * side
    return {
        "id": row,
        "energy": (row / 4).astype(np.float32),
        "name": np.strings.add(b"particle ", np.strings.zfill(row.astype(f"S{digits}"), 6)),
        "flag": row % 2 == 0,
        "when_s": int(spec["native_t0"]) + row,
        "when_us": (row % 4) * 250_000,
        "color": (row % 3).astype(np.uint8),
        "vec": np.stack([row, row + 1, row + 2], axis=1).astype(np.float32),
        "pos_x": row * 0.25,
        "pos_y": -row * 0.25,
        "earray": np.arange(3 * rows, dtype=np.float64).reshape(rows, 3),
        "carray": (np.arange(cells) % 1000).astype(np.int16).reshape(-1, side),
        "vlarray": [np.arange(k % 7, dtype=np.int32) + k for k in range(int(spec["vlarray_rows"]))],
    }


def write_store(path: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Write pandas_store.h5 to ``path`` with pandas and PyTables; returns a JSON-able report.

    CHILD PROCESS ONLY (see the module docstring): calling it in the parent would import
    pandas and tables there. The pandas part is written, read back and freed before the
    PyTables part is built, which keeps the peak memory down (measured at 10**6 rows).
    """
    import sys
    import warnings

    import numpy as np
    import pandas as pd
    import tables

    rows = int(spec["rows"])
    values = frame_values(spec)
    obj = np.empty(rows, dtype=object)  # Python ints, strings and None: pandas must pickle it
    obj[0::3] = range(0, rows, 3)
    obj[1::3] = [f"item {i}" for i in range(1, rows, 3)]
    frame = pd.DataFrame(
        {
            "id": values["id"],
            "value": values["value"],
            "flag": values["flag"],
            "when": values["when_ns"].astype("datetime64[ns]"),
            "label": pd.array(values["label"], dtype="str"),
            "obj": pd.Series(obj, dtype=object),
        }
    )
    columns = pd.MultiIndex.from_tuples(
        [tuple(c) for c in spec["multi_columns"]], names=list(spec["multi_names"])
    )
    multi = pd.DataFrame(values["multi"], columns=columns)
    series = pd.Series(values["series"], name="half")
    del values, obj
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pd.HDFStore(path, mode="w") as store:
            store.put("fixed", frame, format="fixed", track_times=False)
            store.put(
                "table",
                frame.drop(columns=["obj"]),
                format="table",
                data_columns=True,
                complib=spec["complib"],
                complevel=int(spec["complevel"]),
                track_times=False,
            )
            store.put("series", series, format="fixed", track_times=False)
            store.put("multi", multi, format="fixed", track_times=False)
            keys = sorted(store.keys())
    # pandas reads its own keys back: all of /fixed (only pandas may unpickle its blocks), the
    # ends of /table (the parent compares every row of it with h5py; a full read here would
    # add about 200 MB at 10**6 rows).
    with pd.HDFStore(path, mode="r") as store:
        pd.testing.assert_frame_equal(store["fixed"], frame)
        pd.testing.assert_frame_equal(store["multi"], multi)
        pd.testing.assert_series_equal(store["series"], series)
        expected = frame.drop(columns=["obj"])
        ends = 1000
        head = store.select("table", stop=ends)
        tail = store.select("table", start=max(rows - ends, 0))
        pd.testing.assert_frame_equal(head, expected.iloc[:ends])
        pd.testing.assert_frame_equal(tail, expected.iloc[max(rows - ends, 0) :])
        table_dtypes = {str(name): str(dtype) for name, dtype in head.dtypes.items()}
    dtypes = {str(name): str(dtype) for name, dtype in frame.dtypes.items()}
    del frame, multi, series, expected, head, tail

    native = native_values(spec)
    with tables.open_file(path, mode="a") as h5:
        group = h5.create_group("/", "native", "PyTables native objects")
        colors = list(spec["colors"])
        description = {
            "id": tables.Int64Col(pos=0),
            "energy": tables.Float32Col(pos=1),
            "name": tables.StringCol(16, pos=2),
            "flag": tables.BoolCol(pos=3),
            "when": tables.Time64Col(pos=4),
            "color": tables.EnumCol(tables.Enum(colors), colors[0], base="uint8", pos=5),
            "vec": tables.Float32Col(shape=(3,), pos=6),
            "pos": {"x": tables.Float64Col(pos=0), "y": tables.Float64Col(pos=1), "_v_pos": 7},
        }
        table = h5.create_table(
            group,
            "table",
            description,
            "PyTables table",
            expectedrows=max(rows, 1),
            track_times=False,
        )
        records = np.zeros(rows, dtype=table.description._v_dtype)
        for name in ("id", "energy", "name", "flag", "color", "vec"):
            records[name] = native[name]
        records["when"] = native["when_s"] + native["when_us"] / 1e6  # Time64 takes seconds
        records["pos"]["x"] = native["pos_x"]
        records["pos"]["y"] = native["pos_y"]
        table.append(records)
        table.flush()
        del records
        table.cols.id.create_index()
        earray = h5.create_earray(
            group,
            "earray",
            tables.Float64Atom(),
            shape=(0, 3),
            title="PyTables EArray",
            expectedrows=max(rows, 1),
            track_times=False,
        )
        earray.append(native["earray"])
        carray = h5.create_carray(
            group,
            "carray",
            tables.Int16Atom(),
            shape=tuple(spec["carray_shape"]),
            title="PyTables CArray",
            filters=tables.Filters(complevel=4, complib="zlib", shuffle=True),
            track_times=False,
        )
        carray[:] = native["carray"]
        vlarray = h5.create_vlarray(
            group, "vlarray", tables.Int32Atom(), "PyTables VLArray", track_times=False
        )
        for ragged in native["vlarray"]:
            vlarray.append(ragged)
        vlunicode = h5.create_vlarray(
            group, "vlunicode", tables.VLUnicodeAtom(), "unicode VLArray", track_times=False
        )
        for text in spec["vlunicode"]:
            vlunicode.append(text)
    return {
        "pandas": str(pd.__version__),
        "tables": str(tables.__version__),
        "hdf5": str(tables.hdf5_version),
        "python": sys.version.split()[0],
        "h5py_imported": "h5py" in sys.modules,
        "keys": keys,
        "dtypes": dtypes,
        "table_dtypes": table_dtypes,
        "warnings": sorted(
            {f"{w.category.__name__}: {' '.join(str(w.message).split())}" for w in caught}
        ),
    }


# --- parent side ------------------------------------------------------------------------------

_CHILD_FUNCTIONS: Final = (frame_values, native_values, write_store)
_CHILD_MAIN: Final = (
    "import json\nimport sys\n\n"
    "_report = write_store(sys.argv[1], json.loads(sys.argv[2]))\n"
    "sys.stdout.write('\\n' + json.dumps(_report) + '\\n')\n"
)


def child_program() -> str:
    """The program the child runs: the source of the shared functions plus a call."""
    sources = [textwrap.dedent(inspect.getsource(fn)) for fn in _CHILD_FUNCTIONS]
    return "\n\n".join(["from __future__ import annotations", *sources, _CHILD_MAIN])


def make_spec(rows: int, seed: int) -> dict[str, Any]:
    """Every parameter of the child, as JSON: shared constants travel here, not as globals."""
    return {
        "rows": rows,
        "seed": seed,
        "t0_ns": T0_NS,
        "native_t0": NATIVE_T0,
        "colors": list(COLORS),
        "complib": COMPLIB,
        "complevel": COMPLEVEL,
        "carray_shape": list(CARRAY_SHAPE),
        "vlarray_rows": VLARRAY_ROWS,
        "vlunicode": list(VLUNICODE),
        "multi_columns": [list(c) for c in MULTI_COLUMNS],
        "multi_names": list(MULTI_NAMES),
    }


def run_child(path: Path, spec: Mapping[str, Any], *, timeout: float = CHILD_TIMEOUT) -> Any:
    """Write ``path`` in a child process (``python -I -``, the program on stdin); returns the
    child's report."""
    proc = subprocess.run(
        [sys.executable, "-I", "-", str(path), json.dumps(spec)],
        input=child_program(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stderr.strip()[-4000:]
        hint = (
            " (pandas and tables come from the 'fixtures' dependency group)"
            if "ModuleNotFoundError" in tail
            else ""
        )
        raise RuntimeError(
            f"the pandas/PyTables child process failed with exit status {proc.returncode}"
            f"{hint}:\n{tail}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("the pandas/PyTables child process printed no report")
    return json.loads(lines[-1])


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def describe_type(tid: Any) -> str:
    """A one-line description of an HDF5 datatype, built from h5py's low-level TypeID (works
    for classes h5py cannot map to NumPy, such as TIME)."""
    cls = tid.get_class()
    size = int(tid.get_size())
    if cls in (h5py.h5t.INTEGER, h5py.h5t.FLOAT, h5py.h5t.BITFIELD):
        if cls == h5py.h5t.INTEGER:
            name = f"{'int' if tid.get_sign() == h5py.h5t.SGN_2 else 'uint'}{8 * size}"
        else:
            name = f"{'float' if cls == h5py.h5t.FLOAT else 'bitfield'}{8 * size}"
        return name + (" (big-endian)" if tid.get_order() == h5py.h5t.ORDER_BE else "")
    if cls == h5py.h5t.TIME:
        return f"time ({size} bytes)"
    if cls == h5py.h5t.STRING:
        cset = "utf-8" if tid.get_cset() == h5py.h5t.CSET_UTF8 else "ascii"
        if tid.is_variable_str():
            return f"string (vlen, {cset})"
        return f"string[{size}] ({cset}, {_STRPAD.get(tid.get_strpad(), 'pad?')})"
    if cls == h5py.h5t.ENUM:
        labels = ", ".join(
            f"{tid.get_member_name(i).decode('utf-8')}={int(tid.get_member_value(i))}"
            for i in range(int(tid.get_nmembers()))
        )
        return f"enum {describe_type(tid.get_super())} {{{labels}}}"
    if cls == h5py.h5t.VLEN:
        return f"vlen {describe_type(tid.get_super())}[]"
    if cls == h5py.h5t.ARRAY:
        dims = "×".join(str(int(d)) for d in tid.get_array_dims())
        return f"{describe_type(tid.get_super())}[{dims}]"
    if cls == h5py.h5t.COMPOUND:
        members = ", ".join(
            f"{tid.get_member_name(i).decode('utf-8')}: {describe_type(tid.get_member_type(i))}"
            for i in range(int(tid.get_nmembers()))
        )
        return f"compound {{{members}}}"
    if cls == h5py.h5t.OPAQUE:
        return f"opaque[{size}]"
    if cls == h5py.h5t.REFERENCE:
        return "reference"
    return f"class {int(cls)} ({size} bytes)"


def raw_dtype(tid: Any) -> np.dtype[Any]:
    """The NumPy layout of the bytes of an HDF5 type with no conversion at all: TIME members
    become integers of their size, bitfields unsigned integers, enums their base type."""
    cls = tid.get_class()
    size = int(tid.get_size())
    if cls == h5py.h5t.TIME:
        little = tid.equal(h5py.h5t.UNIX_D64LE) or tid.equal(h5py.h5t.UNIX_D32LE)
        return np.dtype(f"{'<' if little else '>'}i{size}")
    if cls in (h5py.h5t.INTEGER, h5py.h5t.FLOAT, h5py.h5t.BITFIELD):
        order = ">" if tid.get_order() == h5py.h5t.ORDER_BE else "<"
        signed = cls == h5py.h5t.INTEGER and tid.get_sign() == h5py.h5t.SGN_2
        kind = "f" if cls == h5py.h5t.FLOAT else "i" if signed else "u"
        return np.dtype(f"{order}{kind}{size}")
    if cls == h5py.h5t.ENUM:
        return raw_dtype(tid.get_super())
    if cls == h5py.h5t.STRING and not tid.is_variable_str():
        return np.dtype(f"S{size}")
    if cls == h5py.h5t.ARRAY:
        return np.dtype((raw_dtype(tid.get_super()), tuple(int(d) for d in tid.get_array_dims())))
    if cls == h5py.h5t.COMPOUND:
        count = int(tid.get_nmembers())
        return np.dtype(
            {
                "names": [tid.get_member_name(i).decode("utf-8") for i in range(count)],
                "formats": [raw_dtype(tid.get_member_type(i)) for i in range(count)],
                "offsets": [int(tid.get_member_offset(i)) for i in range(count)],
                "itemsize": size,
            }
        )
    raise ValueError(f"no raw layout for {describe_type(tid)}")


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _attr_text(obj: Any, name: str) -> str | None:
    if name not in obj.attrs:
        return None
    value = obj.attrs[name]
    return _text(value.item() if isinstance(value, np.ndarray) else value)


def _looks_pickled(value: Any) -> bool:
    """A string attribute holding a pickle (PyTables pickles lists and dicts, protocol 0)."""
    raw = value.item() if isinstance(value, np.ndarray) and value.shape == () else value
    if not isinstance(raw, bytes):
        return False
    return (raw.startswith(b"(") and raw.endswith(b".")) or raw.startswith(b"\x80")


_MEANINGS: Final = {
    "/fixed": "pandas DataFrame, fixed format",
    "/fixed/axis0": "column labels",
    "/fixed/axis1": "row index",
    "/table": "pandas DataFrame, table format (data_columns=True, blosc2:zstd level 5)",
    "/table/table": "the rows: the index plus one column per data column",
    "/table/_i_table": "PyTables indexes pandas created for the data columns",
    "/series": "pandas Series, fixed format",
    "/series/index": "row index",
    "/series/values": "values",
    "/multi": "pandas DataFrame with two-level MultiIndex columns, fixed format",
    "/multi/axis1": "row index",
    "/multi/block0_values": "values of the four columns",
    "/native": "PyTables native objects",
    "/native/table": "PyTables Table: Int64, Float32, String(16), Bool, Time64, Enum, "
    "Float32[3] and nested columns",
    "/native/_i_table": "PyTables indexes of /native/table",
    "/native/earray": "PyTables EArray float64 (N, 3), extendable along axis 0",
    "/native/carray": "PyTables CArray int16 (256, 256), zlib level 4 + shuffle",
    "/native/vlarray": "PyTables VLArray of int32 rows of length k % 7",
    "/native/vlunicode": "PyTables VLArray of strings stored as UCS-4 code points",
}
_PATTERNS: Final = (
    (re.compile(r"^/fixed/block(\d+)_items$"), "column names of block {0}"),
    (re.compile(r"^/multi/axis0_level(\d+)$"), "column MultiIndex: labels of level {0}"),
    (re.compile(r"^/multi/axis0_label(\d+)$"), "column MultiIndex: codes of level {0}"),
    (re.compile(r"^/multi/block0_items_level(\d+)$"), "block 0 columns: labels of level {0}"),
    (re.compile(r"^/multi/block0_items_label(\d+)$"), "block 0 columns: codes of level {0}"),
    (re.compile(r"^/(?:table|native)/_i_table/(\w+)$"), "PyTables index of column {0}"),
    (re.compile(r"^/(?:table|native)/_i_table/(\w+)/(\w+)$"), "index of column {0}: {1} array"),
)


def _meaning(path: str, blocks: Mapping[str, Mapping[str, Any]]) -> str:
    if path in blocks:
        block = blocks[path]
        noun = "column" if len(block["columns"]) == 1 else "columns"
        columns = f"{noun} {', '.join(block['columns'])}"
        if block["pickled"]:
            return f"pickled Python objects of {columns} (never unpickle)"
        return f"values of {columns}"
    if path in _MEANINGS:
        return _MEANINGS[path]
    for pattern, template in _PATTERNS:
        match = pattern.match(path)
        if match:
            return template.format(*match.groups())
    raise AssertionError(f"pandas_store.h5 has an unexpected object {path}")


def _filters(dset: h5py.Dataset) -> list[dict[str, Any]]:
    dcpl = dset.id.get_create_plist()
    if dcpl.get_layout() != h5py.h5d.CHUNKED:
        return []
    found = []
    for i in range(int(dcpl.get_nfilters())):
        code, flags, cd_values, name = dcpl.get_filter(i)
        found.append(
            {
                "id": int(code),
                "flags": int(flags),
                "cd_values": [int(v) for v in cd_values],
                "name": _text(name),
            }
        )
    return found


def _describe_object(obj: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"class": _attr_text(obj, "CLASS")}
    if isinstance(obj, h5py.Dataset):
        entry["kind"] = "dataset"
        entry["hdf5_type"] = describe_type(obj.id.get_type())
        entry["shape"] = [int(s) for s in obj.shape]
        entry["maxshape"] = [None if m is None else int(m) for m in obj.maxshape]
        entry["chunks"] = None if obj.chunks is None else [int(c) for c in obj.chunks]
        entry["filters"] = [f["id"] for f in _filters(obj)]
    else:
        entry["kind"] = "group"
    return entry


def _fixed_blocks(f: h5py.File, key: str) -> dict[str, dict[str, Any]]:
    """The dtype blocks of a fixed-format frame: values path -> columns, type, pickled."""
    group = f[key]
    blocks = {}
    for b in range(int(group.attrs["nblocks"])):
        values = group[f"block{b}_values"]
        pickled = _attr_text(values, "PSEUDOATOM") == "object"
        blocks[values.name] = {
            "columns": [_text(c) for c in group[f"block{b}_items"][...]],
            "hdf5_type": describe_type(values.id.get_type()),
            "shape": [int(s) for s in values.shape],
            "pickled": pickled,
            "attrs": {
                name: _attr_text(values, name)
                for name in ("CLASS", "PSEUDOATOM", "value_type")
                if name in values.attrs
            },
        }
    return blocks


def _member(tid: Any, name: str) -> Any:
    return tid.get_member_type(tid.get_member_index(name.encode("utf-8")))


def _verify_fixed(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    _check(_attr_text(f["/fixed"], "pandas_type") == "frame", "/fixed pandas_type")
    blocks = _fixed_blocks(f, "/fixed")
    by_column = {c: path for path, b in blocks.items() for c in b["columns"]}
    _check(sorted(by_column) == sorted(FRAME_COLUMNS), f"/fixed columns {sorted(by_column)}")
    expected = {
        "id": values["id"],
        "value": values["value"],
        "flag": values["flag"].astype(np.uint8),
        "when": values["when_ns"],
    }
    for column, want in expected.items():
        block = blocks[by_column[column]]
        _check(len(block["columns"]) == 1 and not block["pickled"], f"/fixed {column} block")
        got = f[by_column[column]][...]
        _check(got.shape == (rows, 1) and np.array_equal(got[:, 0], want), f"/fixed {column}")
    _check(blocks[by_column["flag"]]["hdf5_type"] == "bitfield8", "/fixed bool block type")
    _check(
        blocks[by_column["when"]]["attrs"].get("value_type") == "datetime64[ns]",
        "/fixed datetime block",
    )
    pickled = {path: b for path, b in blocks.items() if b["pickled"]}
    _check(
        sorted(c for b in pickled.values() for c in b["columns"]) == ["label", "obj"],
        f"/fixed pickled blocks {pickled}",
    )
    for path, block in pickled.items():
        _check(block["hdf5_type"] == "vlen uint8[]" and block["shape"] == [1], f"{path} type")
        raw = bytes(f[path][0])  # the pickle's bytes; never unpickled
        _check(raw[:1] == b"\x80" and raw[-1:] == b".", f"{path} does not hold a pickle")
        block["pickle_protocol"] = raw[1]
        block["pickle_bytes"] = len(raw)
    _check([_text(c) for c in f["/fixed/axis0"][...]] == list(FRAME_COLUMNS), "/fixed column order")
    _check(np.array_equal(f["/fixed/axis1"][...], np.arange(rows)), "/fixed row index")
    return blocks


def _verify_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    group = f["/table"]
    _check(_attr_text(group, "pandas_type") == "frame_table", "/table pandas_type")
    _check(_attr_text(group, "table_type") == "appendable_frame", "/table table_type")
    dset = group["table"]
    names = list(dset.dtype.names)
    _check(names == ["index", *TABLE_COLUMNS], f"/table/table columns {names}")
    filters = _filters(dset)
    _check(
        [flt["id"] for flt in filters] == [BLOSC2_FILTER_ID]
        and filters[0]["cd_values"][4:] == [COMPLEVEL, 1, 5],  # level, shuffle, zstd
        f"/table/table filters {filters}",
    )
    _check(int(dset.attrs["NROWS"]) == rows, "/table/table NROWS")
    data = dset[...]
    for column, want in (
        ("index", values["id"]),
        ("id", values["id"]),
        ("value", values["value"]),
        ("flag", values["flag"].astype(np.uint8)),
        ("when", values["when_ns"]),
        ("label", values["label"].astype("S")),
    ):
        _check(np.array_equal(data[column], want), f"/table/table {column}")
    ftype = dset.id.get_type()
    pickled_attrs = sorted(name for name in group.attrs if _looks_pickled(group.attrs[name]))
    _check({"non_index_axes", "values_cols"} <= set(pickled_attrs), f"/table {pickled_attrs}")
    return {
        "columns": names,
        "hdf5_type": describe_type(ftype),
        "flag": describe_type(_member(ftype, "flag")),
        "label": describe_type(_member(ftype, "label")),
        "filters": filters,
        "indexed_columns": sorted(group["_i_table"]),
        "pickled_attributes": pickled_attrs,
    }


def _verify_native_table(f: h5py.File, values: Mapping[str, Any], rows: int) -> dict[str, Any]:
    dset = f["/native/table"]
    _check(_attr_text(dset, "CLASS") == "TABLE", "/native/table CLASS")
    _check(int(dset.attrs["NROWS"]) == rows, "/native/table NROWS")
    ftype = dset.id.get_type()
    classes = {
        "id": h5py.h5t.INTEGER,
        "energy": h5py.h5t.FLOAT,
        "name": h5py.h5t.STRING,
        "flag": h5py.h5t.BITFIELD,
        "when": h5py.h5t.TIME,
        "color": h5py.h5t.ENUM,
        "vec": h5py.h5t.ARRAY,
        "pos": h5py.h5t.COMPOUND,
    }
    members = {
        ftype.get_member_name(i).decode("utf-8"): ftype.get_member_type(i)
        for i in range(int(ftype.get_nmembers()))
    }
    _check(list(members) == list(classes), f"/native/table members {list(members)}")
    for name, cls in classes.items():
        _check(members[name].get_class() == cls, f"/native/table {name}: {members[name]}")
    try:
        dtype_error = None
        _ = dset.dtype
    except Exception as exc:  # h5py has no NumPy equivalent for the TIME class
        dtype_error = f"{type(exc).__name__}: {exc}"
    _check(dtype_error is not None, "h5py mapped the Time64 member to NumPy")
    records = np.empty(rows, dtype=raw_dtype(ftype))
    dset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, records, mtype=ftype)  # raw bytes, no conversion
    when = records["when"].astype(np.int64)
    for label, ok in (
        ("id", np.array_equal(records["id"], values["id"])),
        ("energy", np.array_equal(records["energy"], values["energy"])),
        ("name", np.array_equal(records["name"], values["name"])),
        ("flag", np.array_equal(records["flag"], values["flag"].astype(np.uint8))),
        ("when seconds", np.array_equal(when >> 32, values["when_s"])),
        ("when microseconds", np.array_equal(when & 0xFFFFFFFF, values["when_us"])),
        ("color", np.array_equal(records["color"], values["color"])),
        ("vec", np.array_equal(records["vec"], values["vec"])),
        ("pos.x", np.array_equal(records["pos"]["x"], values["pos_x"])),
        ("pos.y", np.array_equal(records["pos"]["y"], values["pos_y"])),
    ):
        _check(ok, f"/native/table {label} values")
    _check(_attr_text(f["/native/_i_table/id"], "CLASS") == "INDEX", "/native/table index")
    return {
        "hdf5_type": describe_type(ftype),
        "members": {name: describe_type(tid) for name, tid in members.items()},
        "h5py_dtype_error": dtype_error,
        "indexed_columns": sorted(f["/native/_i_table"]),
    }


def _verify_arrays(f: h5py.File, values: Mapping[str, Any], rows: int) -> None:
    earray = f["/native/earray"]
    _check(_attr_text(earray, "CLASS") == "EARRAY", "/native/earray CLASS")
    _check(earray.shape == (rows, 3) and earray.maxshape == (None, 3), "/native/earray shape")
    _check(np.array_equal(earray[...], values["earray"]), "/native/earray values")
    carray = f["/native/carray"]
    _check(_attr_text(carray, "CLASS") == "CARRAY", "/native/carray CLASS")
    _check([flt["id"] for flt in _filters(carray)] == [2, 1], "/native/carray filters")
    _check(np.array_equal(carray[...], values["carray"]), "/native/carray values")
    vlarray = f["/native/vlarray"]
    _check(describe_type(vlarray.id.get_type()) == "vlen int32[]", "/native/vlarray type")
    stored = vlarray[...]
    _check(
        len(stored) == len(values["vlarray"])
        and all(np.array_equal(a, b) for a, b in zip(stored, values["vlarray"], strict=True)),
        "/native/vlarray values",
    )
    vlunicode = f["/native/vlunicode"]
    _check(_attr_text(vlunicode, "PSEUDOATOM") == "vlunicode", "/native/vlunicode PSEUDOATOM")
    texts = ["".join(map(chr, codes)) for codes in vlunicode[...]]
    _check(texts == list(VLUNICODE), f"/native/vlunicode values {texts}")


def _verify(path: Path, spec: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    _check(report["h5py_imported"] is False, "the child process imported h5py")
    # pandas 3.1's HDFStore.keys() also lists "/": it takes any group with a child named
    # "table" for a table-format key, and the root holds the key "/table".
    _check(set(PANDAS_KEYS) <= set(report["keys"]), f"HDFStore keys {report['keys']}")
    rows = int(spec["rows"])
    with h5py.File(path, "r") as f:
        _check(list(f) == ["fixed", "multi", "native", "series", "table"], f"root {list(f)}")
        pytables_format = _attr_text(f, "PYTABLES_FORMAT_VERSION")
        values = frame_values(spec)
        blocks = _verify_fixed(f, values, rows)
        table = _verify_table(f, values, rows)
        series = f["/series"]
        _check(_attr_text(series, "pandas_type") == "series", "/series pandas_type")
        _check(np.array_equal(series["values"][...], values["series"]), "/series values")
        _check(np.array_equal(series["index"][...], values["id"]), "/series index")
        multi = f["/multi"]
        _check(_attr_text(multi, "axis0_variety") == "multi", "/multi columns are a MultiIndex")
        _check(np.array_equal(multi["block0_values"][...], values["multi"]), "/multi values")
        levels = [[_text(v) for v in multi[f"axis0_level{k}"][...]] for k in range(2)]
        _check(levels == [["a", "b"], ["x", "y"]], f"/multi levels {levels}")
        values = native_values(spec)  # one half at a time
        native = _verify_native_table(f, values, rows)
        _verify_arrays(f, values, rows)
        del values
        objects: dict[str, dict[str, Any]] = {"/": _describe_object(f)}
        typed: list[str] = []

        def visit(name: str, obj: Any) -> None:
            objects["/" + name] = _describe_object(obj)
            if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
                typed.append("/" + name)

        f.visititems(visit)
        _check(sorted(typed) == list(PANDAS_KEYS), f"groups with a pandas_type: {typed}")
        for obj_path, entry in objects.items():
            if obj_path != "/":
                entry["meaning"] = _meaning(obj_path, blocks)
        objects["/"]["meaning"] = "file root: an HDFStore that PyTables wrote"
    pickled_blocks = [
        {"path": p, **{k: v for k, v in b.items() if k != "pickled"}}
        for p, b in blocks.items()
        if b["pickled"]
    ]
    bool_block = next(p for p, b in blocks.items() if b["columns"] == ["flag"])
    when_block = next(p for p, b in blocks.items() if b["columns"] == ["when"])
    return {
        "pytables_format_version": pytables_format,
        "objects": objects,
        "fixed_blocks": blocks,
        "table": table,
        "native_table": native,
        "hdf5_types": {
            "bool": {
                "/native/table:flag": native["members"]["flag"],
                "/table/table:flag": table["flag"],
                bool_block: blocks[bool_block]["hdf5_type"],
                "h5py_dtype": "uint8",
            },
            "time64": {
                "path": "/native/table",
                "member": "when",
                "hdf5": native["members"]["when"],
                "h5py_dtype_error": native["h5py_dtype_error"],
                "encoding": "little-endian int64: seconds << 32 | microseconds",
            },
            "enum": {
                "path": "/native/table",
                "member": "color",
                "hdf5": native["members"]["color"],
            },
            "datetime64": {
                "path": when_block,
                "hdf5": blocks[when_block]["hdf5_type"],
                "value_type": blocks[when_block]["attrs"]["value_type"],
            },
            "strings": {
                "/table/table:label": table["label"],
                "/native/table:name": native["members"]["name"],
                "/fixed/axis0": objects["/fixed/axis0"]["hdf5_type"],
            },
            "pickled_blocks": pickled_blocks,
            "pickled_attributes": {"/table": table["pickled_attributes"]},
            "vlunicode": {
                "path": "/native/vlunicode",
                "hdf5": objects["/native/vlunicode"]["hdf5_type"],
                "pseudoatom": "vlunicode",
            },
        },
    }


def generate(ctx: FixtureContext) -> FixtureResult:
    """pandas_store.h5: pandas HDFStore keys and PyTables objects, written by a child process."""
    rows = int(ctx.profile.pandas_rows)
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"pandas_store rows must be in [1, {MAX_ROWS}], not {rows}")
    seed = int(ctx.rng(NAME).integers(0, 2**63 - 1))
    spec = make_spec(rows, seed)
    final = ctx.path(FILENAME)
    with atomic_output(final) as partial:
        report = run_child(partial, spec)
        ctx.log(
            f"{FILENAME}: written by pandas {report['pandas']} / PyTables {report['tables']} "
            f"(HDF5 {report['hdf5']}) in a child process"
        )
        found = _verify(partial, spec, report)
    info: dict[str, Any] = {
        "file": FILENAME,
        "rows": rows,
        "seed": seed,
        "writer": dict(report),
        "keys": {
            "/fixed": {
                "format": "fixed",
                "pandas_type": "frame",
                "columns": list(FRAME_COLUMNS),
                "meaning": "DataFrame; its str and object columns are pickled blocks",
            },
            "/table": {
                "format": "table",
                "pandas_type": "frame_table",
                "columns": list(TABLE_COLUMNS),
                "data_columns": list(TABLE_COLUMNS),
                "complib": COMPLIB,
                "complevel": COMPLEVEL,
                "filter_id": BLOSC2_FILTER_ID,
                "meaning": "DataFrame as a PyTables table, every column queryable and indexed",
            },
            "/series": {
                "format": "fixed",
                "pandas_type": "series",
                "name": "half",
                "meaning": "Series of row * 0.5",
            },
            "/multi": {
                "format": "fixed",
                "pandas_type": "frame",
                "columns": [list(c) for c in MULTI_COLUMNS],
                "column_names": list(MULTI_NAMES),
                "meaning": "DataFrame with two-level MultiIndex columns",
            },
        },
        "native": {
            path: _MEANINGS[path]
            for path in (
                "/native/table",
                "/native/earray",
                "/native/carray",
                "/native/vlarray",
                "/native/vlunicode",
            )
        },
        "formulas": dict(FORMULAS),
        "constants": {
            "t0_ns": T0_NS,
            "native_t0": NATIVE_T0,
            "colors": list(COLORS),
            "carray_shape": list(CARRAY_SHAPE),
            "vlarray_rows": VLARRAY_ROWS,
        },
        "vlunicode": list(VLUNICODE),
        "byte_identical_across_runs": False,
        **found,
    }
    return FixtureResult(NAME, files=[FILENAME], info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))
